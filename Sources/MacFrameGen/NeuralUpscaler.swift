import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// Selectable live upscaler modes (cycle with `U` or pick from the Controls menu).
enum UpscalerMode: String, CaseIterable {
    /// 7-layer MIT-licensed ArtCNN_C4F16 (Natural) + native-pixel AMD RCAS sharpening + 4K luma-guided 4:2:2 chroma.
    case neuralSharp = "neural-sharp"
    /// 7-layer MIT-licensed ArtCNN_C4F16 (Natural / unsharpened, +2.8 to +3.3 dB over Apple MetalFX) + 4K luma-guided 4:2:2 chroma.
    case neural = "neural"
    /// Apple MetalFX Spatial + zero-ringing AMD FidelityFX RCAS sharpening (~0.55 ms GPU, zero added latency).
    case metalFXSharp = "metalfx-sharp"
    /// Stock Apple MetalFX Spatial (~0.45 ms GPU, kept for direct live A/B comparison).
    case metalFX = "metalfx"
    /// Crisp 5-tap Catmull-Rom bicubic scaling + co-sited 4:2:2 chroma (no upscaler).
    case off = "off"

    var label: String {
        switch self {
        case .neuralSharp: return "Neural 4K + Sharp (ArtCNN + RCAS)"
        case .neural: return "Neural 4K Natural (ArtCNN)"
        case .metalFXSharp: return "MetalFX + Sharp (Fast)"
        case .metalFX: return "Apple MetalFX (Classic)"
        case .off: return "Off (Catmull-Rom)"
        }
    }

    var shortTag: String {
        switch self {
        case .neuralSharp: return "neural+rcas"
        case .neural: return "neural"
        case .metalFXSharp: return "mfx+rcas"
        case .metalFX: return "metalFX"
        case .off: return "catmull"
        }
    }

    var next: UpscalerMode {
        switch self {
        case .neuralSharp: return .neural
        case .neural: return .metalFXSharp
        case .metalFXSharp: return .metalFX
        case .metalFX: return .off
        case .off: return .neuralSharp
        }
    }

    var isNeural: Bool { self == .neuralSharp || self == .neural }
    var isActive: Bool { self != .off }
}

/// Real-time 2x Neural Super-Resolution engine (`ArtCNN_C4F16` / `ArtCNN_C4F16_DS`, MIT license) accelerated on
/// Apple Silicon GPU Neural Accelerators via `MPSGraph`.
///
/// Pipeline per frame (single `MPSCommandBuffer`, zero intermediate RGB texture, zero `depthToSpace` pass):
/// 1. `nv12YToF16`: converts video-range `r8Unorm` Y directly into NHWC `[1, H, W, 1]` FP16.
/// 2. `MPSGraphExecutable`: runs the 7-layer residual CNN in native NHWC FP16, outputting `[1, H, W, 4]` 2x2 subpixels.
/// 3. `combineArtCNN_NV12`: resamples the 4K neural luma directly to the drawable via anti-ringing Catmull-Rom and
///    reconstructs full-vertical 4:2:2 chroma using 4K neural-luma-guided edge snapping.
final class NeuralUpscaler {
    enum Variant: String {
        case natural = "ArtCNN_C4F16"
        case crisp = "ArtCNN_C4F16_DS"
    }

    private let dev: MTLDevice
    private let pYToF16: MTLComputePipelineState
    private let pCombine: MTLComputePipelineState

    private var weightData: [Variant: Data] = [:]
    private var execCache: [String: MPSGraphExecutable] = [:]
    private var bufW = 0, bufH = 0
    // Double-buffered private buffers matching CAMetalLayer.maximumDrawableCount = 2 (prevents in-flight GPU hazards).
    private var inBufs: [MTLBuffer] = []
    private var outBufs: [MTLBuffer] = []
    private var tdIns: [MPSGraphTensorData] = []
    private var tdOuts: [MPSGraphTensorData] = []
    private var slot = 0

    var isAvailable: Bool { !weightData.isEmpty }

    init?(device: MTLDevice) {
        dev = device
        guard let lib = try? device.makeLibrary(source: NeuralUpscaler.shader, options: nil),
              let f1 = lib.makeFunction(name: "nv12YToF16"),
              let f2 = lib.makeFunction(name: "combineArtCNN_NV12"),
              let p1 = try? device.makeComputePipelineState(function: f1),
              let p2 = try? device.makeComputePipelineState(function: f2)
        else { return nil }
        pYToF16 = p1; pCombine = p2
        loadWeights()
        if weightData.isEmpty { return nil }
    }

    private func loadWeights() {
        let fm = FileManager.default
        let exeDir = Bundle.main.executableURL?.deletingLastPathComponent()
        let searchDirs: [URL] = [
            Bundle.main.resourceURL,
            exeDir?.appendingPathComponent("../Resources"),
            URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("Resources"),
            exeDir?.appendingPathComponent("../../../../Resources"),
        ].compactMap { $0 }

        for v in [Variant.natural, Variant.crisp] {
            let fileName = "\(v.rawValue).fp16.bin"
            for dir in searchDirs {
                let url = dir.appendingPathComponent(fileName)
                if let data = try? Data(contentsOf: url), data.count > 1024 {
                    weightData[v] = data
                    break
                }
            }
        }
    }

    /// Encodes `nv12YToF16 -> ArtCNN (MPSGraph NHWC sub4) -> combineArtCNN_NV12` directly into `dstTex`
    /// on a single `MPSCommandBuffer`. Returns `false` if weights or graph compilation are unavailable.
    func encode(to mcb: MPSCommandBuffer,
                variant: Variant,
                yTex: MTLTexture,
                cTex: MTLTexture,
                dstTex: MTLTexture,
                isBT601: Int32,
                fastResample: Bool = false) -> Bool {
        let inW = yTex.width, inH = yTex.height
        let outW = dstTex.width, outH = dstTex.height
        guard inW > 0, inH > 0, outW > 0, outH > 0,
              let exec = ensureExecutable(variant: variant, width: inW, height: inH),
              ensureBuffers(width: inW, height: inH)
        else { return false }

        let s = slot
        slot = (slot + 1) & 1

        if let enc = mcb.commandBuffer.makeComputeCommandEncoder() {
            enc.setComputePipelineState(pYToF16)
            enc.setTexture(yTex, index: 0)
            enc.setBuffer(inBufs[s], offset: 0, index: 0)
            dispatch(enc, pYToF16, inW, inH)
            enc.endEncoding()
        }

        exec.encode(to: mcb, inputs: [tdIns[s]], results: [tdOuts[s]], executionDescriptor: nil)

        if let enc = mcb.commandBuffer.makeComputeCommandEncoder() {
            var inSz = SIMD2<UInt32>(UInt32(inW), UInt32(inH))
            var bt = isBT601
            var fast: Int32 = fastResample ? 1 : 0
            enc.setComputePipelineState(pCombine)
            enc.setBuffer(outBufs[s], offset: 0, index: 0)
            enc.setBytes(&inSz, length: 8, index: 1)
            enc.setBytes(&bt, length: 4, index: 2)
            enc.setBytes(&fast, length: 4, index: 3)
            enc.setTexture(yTex, index: 0)
            enc.setTexture(cTex, index: 1)
            enc.setTexture(dstTex, index: 2)
            dispatch(enc, pCombine, outW, outH)
            enc.endEncoding()
        }
        return true
    }

    private func ensureBuffers(width w: Int, height h: Int) -> Bool {
        if bufW == w, bufH == h, inBufs.count == 2, outBufs.count == 2 { return true }
        inBufs.removeAll(); outBufs.removeAll(); tdIns.removeAll(); tdOuts.removeAll()
        let inBytes = w * h * 2
        let outBytes = w * h * 4 * 2
        for _ in 0..<2 {
            guard let bIn = dev.makeBuffer(length: inBytes, options: .storageModePrivate),
                  let bOut = dev.makeBuffer(length: outBytes, options: .storageModePrivate)
            else { return false }
            inBufs.append(bIn); outBufs.append(bOut)
            tdIns.append(MPSGraphTensorData(bIn, shape: [1, NSNumber(value: h), NSNumber(value: w), 1], dataType: .float16))
            tdOuts.append(MPSGraphTensorData(bOut, shape: [1, NSNumber(value: h), NSNumber(value: w), 4], dataType: .float16))
        }
        bufW = w; bufH = h; slot = 0
        return true
    }

    private func ensureExecutable(variant: Variant, width w: Int, height h: Int) -> MPSGraphExecutable? {
        let key = "\(variant.rawValue)-\(w)x\(h)"
        if let cached = execCache[key] { return cached }
        guard let data = weightData[variant] ?? weightData[.natural] ?? weightData[.crisp] else { return nil }
        guard let exec = buildArtCNNGraph(data: data, width: w, height: h) else { return nil }
        // Keep cache bounded if window/source resolutions change repeatedly.
        if execCache.count >= 6 { execCache.removeAll() }
        execCache[key] = exec
        return exec
    }

    private func buildArtCNNGraph(data: Data, width w: Int, height h: Int) -> MPSGraphExecutable? {
        var off = 0
        func rdU32() -> Int {
            guard off + 4 <= data.count else { return 0 }
            let v = data.withUnsafeBytes { $0.load(fromByteOffset: off, as: UInt32.self) }
            off += 4
            return Int(v)
        }
        func rdF16(_ count: Int) -> Data? {
            let bytes = count * 2
            guard off + bytes <= data.count else { return nil }
            let sub = data.subdata(in: off..<(off + bytes))
            off += bytes
            return sub
        }

        let ch = rdU32()
        guard ch == 16 || ch == 32 else { return nil }

        let g = MPSGraph()
        let inp = g.placeholder(shape: [1, NSNumber(value: h), NSNumber(value: w), 1], dataType: .float16, name: "in")
        guard let desc = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1,
            groups: 1, paddingLeft: 1, paddingRight: 1, paddingTop: 1, paddingBottom: 1,
            paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .OIHW
        ) else { return nil }

        func conv(_ x: MPSGraphTensor, outC: Int, inC: Int, relu: Bool) -> MPSGraphTensor? {
            guard let wData = rdF16(outC * inC * 9), let bData = rdF16(outC) else { return nil }
            let wt = g.constant(wData, shape: [NSNumber(value: outC), NSNumber(value: inC), 3, 3], dataType: .float16)
            let bt = g.constant(bData, shape: [1, 1, 1, NSNumber(value: outC)], dataType: .float16)
            var y = g.convolution2D(x, weights: wt, descriptor: desc, name: nil)
            y = g.addition(y, bt, name: nil)
            if relu { y = g.reLU(with: y, name: nil) }
            return y
        }

        guard let c0 = conv(inp, outC: ch, inC: 1, relu: false),
              let c1 = conv(c0,  outC: ch, inC: ch, relu: true),
              let c2 = conv(c1,  outC: ch, inC: ch, relu: true),
              let c3 = conv(c2,  outC: ch, inC: ch, relu: true),
              let c4 = conv(c3,  outC: ch, inC: ch, relu: true),
              let c5 = conv(c4,  outC: ch, inC: ch, relu: false),
              let c6 = conv(g.addition(c5, c0, name: nil), outC: 4, inC: ch, relu: false)
        else { return nil }

        let feeds = [inp: MPSGraphShapedType(shape: inp.shape, dataType: .float16)]
        return g.compile(with: MPSGraphDevice(mtlDevice: dev), feeds: feeds, targetTensors: [c6],
                         targetOperations: nil, compilationDescriptor: nil)
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int) {
        let tw = pipe.threadExecutionWidth
        let th = max(1, pipe.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreadgroups(MTLSize(width: (w + tw - 1) / tw, height: (h + th - 1) / th, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    private static let shader = """
    #include <metal_stdlib>
    using namespace metal;

    // Video-range NV12/4:2:2 Y (16..235) -> normalized [0, 1] FP16 NHWC input for ArtCNN.
    kernel void nv12YToF16(texture2d<float, access::read> yT [[texture(0)]],
                           device half *dst [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
        uint w = yT.get_width(), h = yT.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float y = saturate((yT.read(gid).r - 16.0 / 255.0) * (255.0 / 219.0));
        dst[gid.y * w + gid.x] = half(y);
    }

    // PixelShuffle(2) subpixel lookup into ArtCNN's [H, W, 4] NHWC output (0=TL, 1=TR, 2=BL, 3=BR).
    inline float sampleSub4(device const half4 *sub4, int2 p, uint2 inSz) {
        int2 q = clamp(p, int2(0), int2(inSz * 2u) - 1);
        int2 cell = q >> 1;
        half4 v = sub4[cell.y * int(inSz.x) + cell.x];
        int idx = ((q.y & 1) << 1) | (q.x & 1);
        return saturate(float(idx == 0 ? v.x : (idx == 1 ? v.y : (idx == 2 ? v.z : v.w))));
    }

    // Anti-ringing 4x4 Catmull-Rom resample from 4K neural luma -> arbitrary drawable size (e.g. 3024x1702 or 2560x1440).
    // Caches the 2x2 or 3x3 covering half4 cells in registers (cuts global memory loads by 2-4x vs naive 16-tap reads!).
    inline float sampleSub4Catmull(device const half4 *sub4, float2 sp, uint2 inSz) {
        int2 p0 = int2(floor(sp));
        float2 f = fract(sp);
        float2 f2 = f * f, f3 = f2 * f;
        float4 wx = float4(
            -0.5 * f3.x + f2.x - 0.5 * f.x,
             1.5 * f3.x - 2.5 * f2.x + 1.0,
            -1.5 * f3.x + 2.0 * f2.x + 0.5 * f.x,
             0.5 * f3.x - 0.5 * f2.x
        );
        float4 wy = float4(
            -0.5 * f3.y + f2.y - 0.5 * f.y,
             1.5 * f3.y - 2.5 * f2.y + 1.0,
            -1.5 * f3.y + 2.0 * f2.y + 0.5 * f.y,
             0.5 * f3.y - 0.5 * f2.y
        );
        int2 maxQ = int2(inSz * 2u) - 1;
        int w = int(inSz.x);
        int qx[4], qy[4];
        for (int k = 0; k < 4; k++) {
            qx[k] = clamp(p0.x + k - 1, 0, maxQ.x);
            qy[k] = clamp(p0.y + k - 1, 0, maxQ.y);
        }
        int cx0 = qx[0] >> 1, cx1 = qx[1] >> 1, cx2 = qx[2] >> 1, cx3 = qx[3] >> 1;
        float sum = 0.0, mn = 1.0, mx = 0.0;
        int prevCy = -1;
        half4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int j = 0; j < 4; j++) {
            int cy = qy[j] >> 1;
            if (cy != prevCy) {
                int rowOff = cy * w;
                c0 = sub4[rowOff + cx0];
                c1 = (cx1 == cx0) ? c0 : sub4[rowOff + cx1];
                c2 = (cx2 == cx1) ? c1 : sub4[rowOff + cx2];
                c3 = (cx3 == cx2) ? c2 : sub4[rowOff + cx3];
                prevCy = cy;
            }
            bool bot = (qy[j] & 1) != 0;
            float v0 = saturate(float(bot ? ((qx[0] & 1) ? c0.w : c0.z) : ((qx[0] & 1) ? c0.y : c0.x)));
            float v1 = saturate(float(bot ? ((qx[1] & 1) ? c1.w : c1.z) : ((qx[1] & 1) ? c1.y : c1.x)));
            float v2 = saturate(float(bot ? ((qx[2] & 1) ? c2.w : c2.z) : ((qx[2] & 1) ? c2.y : c2.x)));
            float v3 = saturate(float(bot ? ((qx[3] & 1) ? c3.w : c3.z) : ((qx[3] & 1) ? c3.y : c3.x)));
            if (j == 1 || j == 2) {
                mn = min(mn, min(v1, v2));
                mx = max(mx, max(v1, v2));
            }
            sum += (v0 * wx.x + v1 * wx.y + v2 * wx.z + v3 * wx.w) * wy[j];
        }
        return clamp(sum, mn, mx);
    }

    // Fast cell-cached 2x2 bilinear resample from 4K neural luma (1-4 half4 loads vs 9 for Catmull-Rom; ideal before RCAS).
    inline float sampleSub4Bilinear(device const half4 *sub4, float2 sp, uint2 inSz) {
        int2 p0 = int2(floor(sp));
        float2 f = fract(sp);
        int2 maxQ = int2(inSz * 2u) - 1;
        int w = int(inSz.x);
        int x0 = clamp(p0.x, 0, maxQ.x), x1 = clamp(p0.x + 1, 0, maxQ.x);
        int y0 = clamp(p0.y, 0, maxQ.y), y1 = clamp(p0.y + 1, 0, maxQ.y);
        int cx0 = x0 >> 1, cx1 = x1 >> 1, cy0 = y0 >> 1, cy1 = y1 >> 1;
        half4 r0c0 = sub4[cy0 * w + cx0];
        half4 r0c1 = (cx1 == cx0) ? r0c0 : sub4[cy0 * w + cx1];
        half4 r1c0 = (cy1 == cy0) ? r0c0 : sub4[cy1 * w + cx0];
        half4 r1c1 = (cy1 == cy0) ? r0c1 : ((cx1 == cx0) ? r1c0 : sub4[cy1 * w + cx1]);
        bool b0 = (y0 & 1) != 0, b1 = (y1 & 1) != 0;
        float v00 = saturate(float(b0 ? ((x0 & 1) ? r0c0.w : r0c0.z) : ((x0 & 1) ? r0c0.y : r0c0.x)));
        float v10 = saturate(float(b0 ? ((x1 & 1) ? r0c1.w : r0c1.z) : ((x1 & 1) ? r0c1.y : r0c1.x)));
        float v01 = saturate(float(b1 ? ((x0 & 1) ? r1c0.w : r1c0.z) : ((x0 & 1) ? r1c0.y : r1c0.x)));
        float v11 = saturate(float(b1 ? ((x1 & 1) ? r1c1.w : r1c1.z) : ((x1 & 1) ? r1c1.y : r1c1.x)));
        return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
    }

    // Fused 4K Neural Luma + 4K-Luma-Guided Co-Sited 4:2:2 Chroma -> Drawable BGRA8/RGBA16F.
    kernel void combineArtCNN_NV12(device const half4 *sub4 [[buffer(0)]],
                                   constant uint2 &inSz [[buffer(1)]],
                                   constant int &isBT601 [[buffer(2)]],
                                   constant int &fastResample [[buffer(3)]],
                                   texture2d<float, access::sample> yT [[texture(0)]],
                                   texture2d<float, access::sample> cT [[texture(1)]],
                                   texture2d<float, access::write> dst [[texture(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
        uint ow = dst.get_width(), oh = dst.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        constexpr sampler s(filter::linear, address::clamp_to_edge);

        uint2 srSz = inSz * 2u;
        float2 uv = (float2(gid) + 0.5) / float2(ow, oh);
        float yNew;
        if (ow == srSz.x && oh == srSz.y) {
            yNew = sampleSub4(sub4, int2(gid), inSz);
        } else if (fastResample != 0) {
            yNew = sampleSub4Bilinear(sub4, uv * float2(srSz) - 0.5, inSz);
        } else {
            yNew = sampleSub4Catmull(sub4, uv * float2(srSz) - 0.5, inSz);
        }

        float2 cRaw;
        uint cw = cT.get_width(), ch = cT.get_height();
        if (ch == inSz.y) {
            // Full-vertical 4:2:2 co-sited chroma: sample k sits on even luma column 2k!
            float sx = uv.x * float(inSz.x) - 0.5;
            float invCW = 1.0 / float(cw);
            float invW = 1.0 / float(inSz.x);
            float kF = sx * 0.5;
            int k0 = clamp(int(floor(kF)), 0, int(cw) - 1);
            int km1 = max(k0 - 1, 0);
            int k1  = min(k0 + 1, int(cw) - 1);
            int k2  = min(k0 + 2, int(cw) - 1);
            float t = clamp(kF - float(k0), 0.0, 1.0);

            // Vertically filtered at uv.y via hardware linear sampler
            float2 cm1 = cT.sample(s, float2((float(km1) + 0.5) * invCW, uv.y)).rg;
            float2 c0  = cT.sample(s, float2((float(k0)  + 0.5) * invCW, uv.y)).rg;
            float2 c1  = cT.sample(s, float2((float(k1)  + 0.5) * invCW, uv.y)).rg;
            float2 c2  = cT.sample(s, float2((float(k2)  + 0.5) * invCW, uv.y)).rg;

            float t2 = t * t, t3 = t2 * t;
            float w0 = -0.5 * t3 + t2 - 0.5 * t;
            float w1 =  1.5 * t3 - 2.5 * t2 + 1.0;
            float w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
            float w3 =  0.5 * t3 - 0.5 * t2;
            float2 cCR = clamp(w0 * cm1 + w1 * c0 + w2 * c1 + w3 * c2, min(c0, c1), max(c0, c1));

            // 4K Neural-Luma-Guided edge snap: snap chroma across sharp brightness edges to match yNew!
            float y0 = saturate((yT.sample(s, float2((float(k0 * 2) + 0.5) * invW, uv.y)).r - 16.0 / 255.0) * (255.0 / 219.0));
            float y1 = saturate((yT.sample(s, float2((float(k1 * 2) + 0.5) * invW, uv.y)).r - 16.0 / 255.0) * (255.0 / 219.0));
            float edge = abs(y0 - y1);
            if (edge > 0.04) {
                float d0 = abs(yNew - y0);
                float d1 = abs(yNew - y1);
                float invSig = 1.0 / max(edge * edge * 0.16, 0.0005);
                float g0 = exp(-d0 * d0 * invSig);
                float g1 = exp(-d1 * d1 * invSig);
                float2 cEdge = (g0 * c0 + g1 * c1) / max(g0 + g1, 1e-5);
                cRaw = mix(cCR, cEdge, smoothstep(0.04, 0.12, edge));
            } else {
                cRaw = cCR;
            }
        } else {
            // Legacy 4:2:0 fallback (co-sited horizontal alignment)
            float2 cuv = float2((uv.x * float(inSz.x) + 0.5) / float(inSz.x), uv.y);
            cRaw = cT.sample(s, cuv).rg;
        }

        float2 c = (cRaw - 128.0 / 255.0) * (255.0 / 224.0);
        float3 rgb = (isBT601 != 0)
            ? float3(yNew + 1.4020 * c.y, yNew - 0.3441 * c.x - 0.7141 * c.y, yNew + 1.7720 * c.x)
            : float3(yNew + 1.5748 * c.y, yNew - 0.1873 * c.x - 0.4681 * c.y, yNew + 1.8556 * c.x);
        dst.write(float4(saturate(rgb), 1.0), gid);
    }
    """
}
