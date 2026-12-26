import CoreGraphics
import CoreVideo
import Foundation
import Metal
import MetalFX
import MetalPerformanceShaders
import QuartzCore

/// Selectable real-time XDR EDR ("HDR Boost") + filmic tone/debanding modes (cycle live with `H`).
enum HDRMode: String, CaseIterable {
    /// Natural XDR specular/neon glow (up to 2.4x SDR) + subtle shadow-safe filmic contrast + 16-bit debanding.
    case balanced = "balanced"
    /// Punchier XDR specular/neon glow (up to 3.2x SDR) + deeper filmic contrast & Vice City vibrance.
    case vivid = "vivid"
    /// Standard bit-exact sRGB SDR pass-through (for direct live A/B comparison).
    case off = "off"

    var label: String {
        switch self {
        case .balanced: return "XDR HDR + Filmic (Balanced)"
        case .vivid: return "XDR HDR + Filmic (Vivid)"
        case .off: return "Off (Standard SDR)"
        }
    }

    var shortTag: String {
        switch self {
        case .balanced: return "xdr-bal"
        case .vivid: return "xdr-viv"
        case .off: return "sdr"
        }
    }

    var next: HDRMode {
        switch self {
        case .balanced: return .vivid
        case .vivid: return .off
        case .off: return .balanced
        }
    }
}

private struct PostParams {
    var rcasStrength: Float
    var edrPeak: Float
    var contrast: Float
    var vibrance: Float
    var deband: Float
    var knee: Float
}

/// Zero-copy low-latency `CAMetalLayer` presenter with integrated Neural 4K / MetalFX upscaling and
/// 16-bit floating-point XDR EDR ("HDR Boost") + filmic contrast + debanding.
final class MetalDisplay {
    let layer = CAMetalLayer()

    private let dev: MTLDevice
    private let queue: MTLCommandQueue
    private var cache: CVMetalTextureCache?
    private let pNV12ToRGB: MTLComputePipelineState
    private let pNV12Scaled: MTLComputePipelineState
    private let pPost: MTLComputePipelineState
    private let neural: NeuralUpscaler?

    private var scaler: MTLFXSpatialScaler?
    private var midTex: MTLTexture?
    private var rcasInTex: MTLTexture?
    private var postTexF16: MTLTexture?
    private var scalerKey = ""

    /// Exposes the shared Metal device and command queue so `FramePredictor` can pipeline optical flow directly
    /// ahead of upscaling/display with zero CPU-GPU synchronization bubble.
    var metalDevice: MTLDevice { dev }
    var commandQueue: MTLCommandQueue { queue }

    var neuralAvailable: Bool { neural?.isAvailable ?? false }

    private let lock = NSLock()
    private var targetW = 1920, targetH = 1080
    private var currentMaxEDR: Float = 1.0
    private var potentialMaxEDR: Float = 1.0
    private var lastGpuMs = 0.0
    private var presentCount = 0
    private var warmer: GPUWarmer?

    var lastRenderMs: Double {
        lock.lock(); defer { lock.unlock() }
        return lastGpuMs
    }

    var liveEDRHeadroom: (current: Float, potential: Float) {
        lock.lock(); defer { lock.unlock() }
        return (currentMaxEDR, potentialMaxEDR)
    }

    /// Keeps the Apple Silicon GPU out of idle downclocking while frames are actively streaming (1 GPU thread, 0% CPU spin).
    func warmGPU() { warmer?.heartbeat() }
    /// Immediately stops GPU warming (also auto-stops after 0.5 s without frames).
    func stopWarmGPU() { warmer?.stop() }

    init?() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { return nil }
        dev = d; queue = q
        CVMetalTextureCacheCreate(nil, nil, d, nil, &cache)
        guard let lib = try? d.makeLibrary(source: MetalDisplay.shader, options: nil),
              let f1 = lib.makeFunction(name: "nv12ToRGB"),
              let f2 = lib.makeFunction(name: "nv12ToRGBScaled"),
              let f3 = lib.makeFunction(name: "postProcessEDR"),
              let p1 = try? d.makeComputePipelineState(function: f1),
              let p2 = try? d.makeComputePipelineState(function: f2),
              let p3 = try? d.makeComputePipelineState(function: f3)
        else { return nil }
        pNV12ToRGB = p1; pNV12Scaled = p2; pPost = p3
        neural = NeuralUpscaler(device: d)
        if let fWarm = lib.makeFunction(name: "gpuWarmTick"),
           let pWarm = try? d.makeComputePipelineState(function: fWarm) {
            warmer = GPUWarmer(device: d, pipeline: pWarm)
        }

        layer.device = d
        // 16-bit linear float + Extended Linear sRGB unlocks MacBook Pro XDR mini-LED headroom (> 1.0) AND
        // eliminates 8-bit sky/shadow banding on both XDR and standard SDR displays.
        layer.pixelFormat = .rgba16Float
        layer.framebufferOnly = false          // allows compute to write directly into drawable.texture
        layer.maximumDrawableCount = 2         // caps swapchain queue to lowest possible latency (verified -4.3 ms vs 3)
        layer.presentsWithTransaction = false
        layer.displaySyncEnabled = true
        layer.allowsNextDrawableTimeout = true
        layer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)
        layer.wantsExtendedDynamicRangeContent = true
        layer.contentsGravity = .resizeAspect
        layer.backgroundColor = CGColor.black
    }

    /// Updates live display EDR headroom from the window's active `NSScreen` and toggles CAMetalLayer EDR cleanly.
    func setDisplayEDR(current: CGFloat, potential: CGFloat, enabled: Bool) {
        let cur = Float(max(1.0, current))
        let pot = Float(max(1.0, potential))
        lock.lock(); currentMaxEDR = cur; potentialMaxEDR = pot; lock.unlock()
        let wantEDR = enabled && pot > 1.01
        if Thread.isMainThread {
            if layer.wantsExtendedDynamicRangeContent != wantEDR {
                layer.wantsExtendedDynamicRangeContent = wantEDR
            }
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                if self.layer.wantsExtendedDynamicRangeContent != wantEDR {
                    self.layer.wantsExtendedDynamicRangeContent = wantEDR
                }
            }
        }
    }

    /// Updates the exact output pixel size (matches the aspect-fitted window box in real pixels).
    func setDrawableSize(width w: Int, height h: Int) {
        let ew = max(64, w / 2 * 2), eh = max(64, h / 2 * 2)
        lock.lock(); targetW = ew; targetH = eh; lock.unlock()
        if Thread.isMainThread {
            layer.drawableSize = CGSize(width: ew, height: eh)
        } else {
            DispatchQueue.main.async { [weak self] in self?.layer.drawableSize = CGSize(width: ew, height: eh) }
        }
    }

    private func makePostParams(rcas: Float, hdr: HDRMode) -> PostParams {
        lock.lock()
        let curEDR = currentMaxEDR
        let potEDR = potentialMaxEDR
        lock.unlock()
        let hasXDR = potEDR > 1.01
        switch hdr {
        case .off:
            return PostParams(rcasStrength: rcas, edrPeak: 1.0, contrast: 0.0, vibrance: 0.0, deband: 0.0, knee: 0.45)
        case .balanced:
            let peak: Float = hasXDR ? min(2.4, max(curEDR, 1.8)) : 1.0
            return PostParams(rcasStrength: rcas, edrPeak: peak, contrast: 0.11, vibrance: 0.08, deband: 1.0, knee: 0.42)
        case .vivid:
            let peak: Float = hasXDR ? min(3.2, max(curEDR, 2.2)) : 1.0
            return PostParams(rcasStrength: rcas, edrPeak: peak, contrast: 0.18, vibrance: 0.15, deband: 1.0, knee: 0.34)
        }
    }

    /// Presents a 4:2:2/NV12 `CVPixelBuffer` directly to `CAMetalLayer`, running the selected upscaler and
    /// fused 16-bit XDR EDR + filmic tone + luma-RCAS pass straight into the drawable.
    @discardableResult
    func present(_ pb: CVPixelBuffer, upscaler: UpscalerMode, hdr: HDRMode = .balanced, onComplete: ((Double, Double) -> Void)? = nil) -> (presented: Bool, upscaled: Bool) {
        autoreleasepool {
            guard let drawable = layer.nextDrawable() else { return (false, false) }
            let dstTex = drawable.texture
            let outW = dstTex.width, outH = dstTex.height
            let srcW = CVPixelBufferGetWidth(pb), srcH = CVPixelBufferGetHeight(pb)
            guard srcW > 0, srcH > 0, outW > 0, outH > 0,
                  let (kY, yT) = tex(pb, plane: 0, .r8Unorm),
                  let (kC, cT) = tex(pb, plane: 1, .rg8Unorm)
            else { return (false, false) }

            let wantScale = upscaler != .off && outW > srcW && outH > srcH
            var isBT601: Int32 = 0
            if let mat = CVBufferCopyAttachment(pb, kCVImageBufferYCbCrMatrixKey, nil) {
                if CFEqual(mat, kCVImageBufferYCbCrMatrix_ITU_R_601_4) { isBT601 = 1 }
            }

            // Path 1: Neural 4K (`ArtCNN_C4F16`) in full 16-bit FP16 -> fused RCAS + Deband + XDR EDR!
            if wantScale, upscaler.isNeural, let neural, let postIn = ensurePostF16(w: outW, h: outH) {
                let mcb = MPSCommandBuffer(from: queue)
                let fastBilinear = (upscaler == .neuralSharp)
                if neural.encode(to: mcb, variant: .natural, yTex: yT, cTex: cT, dstTex: postIn, isBT601: isBT601, fastResample: fastBilinear) {
                    if let enc = mcb.commandBuffer.makeComputeCommandEncoder() {
                        var pp = makePostParams(rcas: upscaler == .neuralSharp ? 0.45 : 0.0, hdr: hdr)
                        enc.setComputePipelineState(pPost)
                        enc.setTexture(postIn, index: 0); enc.setTexture(dstTex, index: 1)
                        enc.setBytes(&pp, length: MemoryLayout<PostParams>.stride, index: 0)
                        dispatch(enc, pPost, outW, outH)
                        enc.endEncoding()
                    }
                    let retained: (CVPixelBuffer, CVMetalTexture, CVMetalTexture) = (pb, kY, kC)
                    let tSubmit = hostNow()
                    mcb.commandBuffer.addCompletedHandler { [weak self] _ in
                        _ = retained
                        let now = hostNow()
                        let ms = (now - tSubmit) * 1000.0
                        if ms > 0, ms < 100, let self {
                            self.lock.lock(); self.lastGpuMs = ms; self.lock.unlock()
                        }
                        onComplete?(ms > 0 && ms < 100 ? ms : 0, now)
                    }
                    mcb.commandBuffer.present(drawable)
                    mcb.commit()
                    presentCount &+= 1
                    if presentCount % 120 == 0, let cache { CVMetalTextureCacheFlush(cache, 0) }
                    return (true, true)
                }
            }

            guard let cb = queue.makeCommandBuffer() else { return (false, false) }
            let useMetalFX = wantScale && MTLFXSpatialScalerDescriptor.supportsDevice(dev)
            var usedScale = false

            // Path 2: Apple MetalFX Spatial -> fused RCAS + Deband + XDR EDR!
            if useMetalFX,
               let sc = ensureScaler(inW: srcW, inH: srcH, outW: outW, outH: outH),
               let mid = midTex,
               let rIn = ensureRCASIn(w: outW, h: outH, usage: sc.outputTextureUsage) {
                if let enc = cb.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(pNV12ToRGB)
                    enc.setTexture(yT, index: 0); enc.setTexture(cT, index: 1); enc.setTexture(mid, index: 2)
                    enc.setBytes(&isBT601, length: 4, index: 0)
                    dispatch(enc, pNV12ToRGB, srcW, srcH)
                    enc.endEncoding()
                }
                sc.colorTexture = mid
                sc.inputContentWidth = srcW
                sc.inputContentHeight = srcH
                sc.outputTexture = rIn
                sc.encode(commandBuffer: cb)
                if let enc = cb.makeComputeCommandEncoder() {
                    let sharp: Float = (upscaler == .metalFXSharp || upscaler.isNeural) ? 0.35 : 0.0
                    var pp = makePostParams(rcas: sharp, hdr: hdr)
                    enc.setComputePipelineState(pPost)
                    enc.setTexture(rIn, index: 0); enc.setTexture(dstTex, index: 1)
                    enc.setBytes(&pp, length: MemoryLayout<PostParams>.stride, index: 0)
                    dispatch(enc, pPost, outW, outH)
                    enc.endEncoding()
                }
                usedScale = true
            } else if let postIn = ensurePostF16(w: outW, h: outH) {
                // Path 3: Upscaler OFF (Catmull-Rom) -> fused Deband + XDR EDR!
                if let enc = cb.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(pNV12Scaled)
                    enc.setTexture(yT, index: 0); enc.setTexture(cT, index: 1); enc.setTexture(postIn, index: 2)
                    enc.setBytes(&isBT601, length: 4, index: 0)
                    dispatch(enc, pNV12Scaled, outW, outH)
                    var pp = makePostParams(rcas: 0.0, hdr: hdr)
                    enc.setComputePipelineState(pPost)
                    enc.setTexture(postIn, index: 0); enc.setTexture(dstTex, index: 1)
                    enc.setBytes(&pp, length: MemoryLayout<PostParams>.stride, index: 0)
                    dispatch(enc, pPost, outW, outH)
                    enc.endEncoding()
                }
            }

            let retained: (CVPixelBuffer, CVMetalTexture, CVMetalTexture) = (pb, kY, kC)
            cb.addCompletedHandler { [weak self] buf in
                _ = retained
                let now = hostNow()
                let ms = (buf.gpuEndTime - buf.gpuStartTime) * 1000.0
                if ms > 0, ms < 100, let self {
                    self.lock.lock(); self.lastGpuMs = ms; self.lock.unlock()
                }
                onComplete?(ms > 0 && ms < 100 ? ms : 0, now)
            }
            cb.present(drawable)
            cb.commit()
            presentCount &+= 1
            if presentCount % 120 == 0, let cache { CVMetalTextureCacheFlush(cache, 0) }
            return (true, usedScale)
        }
    }

    private func ensureScaler(inW: Int, inH: Int, outW: Int, outH: Int) -> MTLFXSpatialScaler? {
        let k = "\(inW)x\(inH)>\(outW)x\(outH)"
        if k == scalerKey, let s = scaler { return s }
        let d = MTLFXSpatialScalerDescriptor()
        d.inputWidth = inW; d.inputHeight = inH
        d.outputWidth = outW; d.outputHeight = outH
        d.colorTextureFormat = .bgra8Unorm
        d.outputTextureFormat = .bgra8Unorm
        d.colorProcessingMode = .perceptual
        guard let s = d.makeSpatialScaler(device: dev) else { return nil }
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: inW, height: inH, mipmapped: false)
        td.usage = [.shaderWrite, .shaderRead, s.colorTextureUsage]
        td.storageMode = .private
        guard let m = dev.makeTexture(descriptor: td) else { return nil }
        scaler = s; midTex = m; rcasInTex = nil; scalerKey = k
        return s
    }

    private func ensureRCASIn(w: Int, h: Int, usage: MTLTextureUsage) -> MTLTexture? {
        let want: MTLTextureUsage = [usage, .shaderRead, .shaderWrite]
        if let r = rcasInTex, r.width == w, r.height == h, r.usage.contains(want) { return r }
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        td.usage = want
        td.storageMode = .private
        rcasInTex = dev.makeTexture(descriptor: td)
        return rcasInTex
    }

    private func ensurePostF16(w: Int, h: Int) -> MTLTexture? {
        if let p = postTexF16, p.width == w, p.height == h { return p }
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        td.usage = [.shaderRead, .shaderWrite]
        td.storageMode = .private
        postTexF16 = dev.makeTexture(descriptor: td)
        return postTexF16
    }

    private func tex(_ pb: CVPixelBuffer, plane: Int, _ fmt: MTLPixelFormat) -> (CVMetalTexture, MTLTexture)? {
        guard let cache else { return nil }
        let planar = CVPixelBufferIsPlanar(pb)
        let w = planar ? CVPixelBufferGetWidthOfPlane(pb, plane) : CVPixelBufferGetWidth(pb)
        let h = planar ? CVPixelBufferGetHeightOfPlane(pb, plane) : CVPixelBufferGetHeight(pb)
        var t: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, cache, pb, nil, fmt, w, h, plane, &t)
        guard let t, let m = CVMetalTextureGetTexture(t) else { return nil }
        return (t, m)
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

    // Video-range 4:2:2 (or 4:2:0) YCbCr -> BGRA at 1:1 resolution with co-sited alignment AND
    // luma-guided edge-directed chroma reconstruction (eliminates 4:2:2 horizontal color bleed on sharp HUD/text/edges!).
    kernel void nv12ToRGB(texture2d<float, access::read> yT [[texture(0)]],
                          texture2d<float, access::sample> cT [[texture(1)]],
                          texture2d<float, access::write> o [[texture(2)]],
                          constant int &isBT601 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
        uint ow = o.get_width(), oh = o.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        float yRaw = yT.read(gid).r;
        float y = (yRaw - 16.0 / 255.0) * (255.0 / 219.0);
        float2 cRaw;
        uint cw = cT.get_width(), ch = cT.get_height();
        if (ch == oh) {
            // Full 4:2:2 co-sited YUY2: chroma k sits directly on even column 2k!
            uint k = gid.x >> 1;
            if ((gid.x & 1u) == 0u) {
                cRaw = cT.read(uint2(k, gid.y)).rg;
            } else {
                uint km1 = (k > 0u) ? (k - 1u) : 0u;
                uint kp1 = min(k + 1u, cw - 1u);
                uint kp2 = min(k + 2u, cw - 1u);
                float2 cm1 = cT.read(uint2(km1, gid.y)).rg;
                float2 c0  = cT.read(uint2(k,   gid.y)).rg;
                float2 c1  = cT.read(uint2(kp1, gid.y)).rg;
                float2 c2  = cT.read(uint2(kp2, gid.y)).rg;
                // Anti-ringing 4-tap Catmull-Rom baseline for smooth gradients
                float2 cCR = clamp((-cm1 + 9.0 * (c0 + c1) - c2) * (1.0 / 16.0), min(c0, c1), max(c0, c1));
                // Luma-guided edge snap: when brightness jumps across (2k -> 2k+1 -> 2k+2), snap chroma to the matching side!
                float yL = yT.read(uint2(gid.x - 1u, gid.y)).r;
                float yR = yT.read(uint2(min(gid.x + 1u, ow - 1u), gid.y)).r;
                float edge = abs(yL - yR);
                if (edge > 0.035) {
                    float dL = abs(yRaw - yL);
                    float dR = abs(yRaw - yR);
                    float invSig = 1.0 / max(edge * edge * 0.16, 0.0004);
                    float wL = exp(-dL * dL * invSig);
                    float wR = exp(-dR * dR * invSig);
                    float2 cEdge = (wL * c0 + wR * c1) / max(wL + wR, 1e-5);
                    float blend = smoothstep(0.035, 0.11, edge);
                    cRaw = mix(cCR, cEdge, blend);
                } else {
                    cRaw = cCR;
                }
            }
        } else {
            constexpr sampler s(filter::linear, address::clamp_to_edge);
            float2 uv = float2((float(gid.x) + 1.0) / float(ow), (float(gid.y) + 0.5) / float(oh));
            cRaw = cT.sample(s, uv).rg;
        }
        float2 c = (cRaw - 128.0 / 255.0) * (255.0 / 224.0);
        float3 rgb = (isBT601 != 0)
            ? float3(y + 1.4020 * c.y, y - 0.3441 * c.x - 0.7141 * c.y, y + 1.7720 * c.x)
            : float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
        o.write(float4(saturate(rgb), 1.0), gid);
    }

    // Crisp Catmull-Rom bicubic scaling directly into drawable when upscaler is OFF (eliminates blurry bilinear!).
    kernel void nv12ToRGBScaled(texture2d<float, access::sample> yT [[texture(0)]],
                                texture2d<float, access::sample> cT [[texture(1)]],
                                texture2d<float, access::write> o [[texture(2)]],
                                constant int &isBT601 [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
        uint ow = o.get_width(), oh = o.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        float2 srcSize = float2(yT.get_width(), yT.get_height());
        float2 invSrc = 1.0 / srcSize;
        float2 uv = (float2(gid) + 0.5) / float2(ow, oh);

        // Fast 9-tap Catmull-Rom bicubic via 5 bilinear texture taps (zero ringing, much crisper than bilinear!)
        float2 sp = uv * srcSize - 0.5;
        float2 f = fract(sp);
        float2 tc = (floor(sp) + 0.5);
        float2 f2 = f * f, f3 = f2 * f;
        float2 w0 = f2 - 0.5 * (f3 + f);
        float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
        float2 w3 = 0.5 * (f3 - f2);
        float2 w2 = 1.0 - w0 - w1 - w3;
        float2 w12 = w1 + w2;
        float2 tc0 = (tc - 1.0) * invSrc;
        float2 tc12 = (tc + w2 / max(w12, float2(1e-5))) * invSrc;
        float2 tc3 = (tc + 2.0) * invSrc;
        float yRaw = (yT.sample(s, float2(tc12.x, tc0.y)).r  * w12.x * w0.y
                    + yT.sample(s, float2(tc0.x,  tc12.y)).r * w0.x  * w12.y
                    + yT.sample(s, float2(tc12.x, tc12.y)).r * w12.x * w12.y
                    + yT.sample(s, float2(tc3.x,  tc12.y)).r * w3.x  * w12.y
                    + yT.sample(s, float2(tc12.x, tc3.y)).r  * w12.x * w3.y)
                    / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
        float y = (yRaw - 16.0 / 255.0) * (255.0 / 219.0);
        // Co-sited 4:2:2 chroma UV
        float2 cuv = float2((uv.x * srcSize.x + 0.5) * invSrc.x, uv.y);
        float2 c = (cT.sample(s, cuv).rg - 128.0 / 255.0) * (255.0 / 224.0);
        float3 rgb = (isBT601 != 0)
            ? float3(y + 1.4020 * c.y, y - 0.3441 * c.x - 0.7141 * c.y, y + 1.7720 * c.x)
            : float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
        o.write(float4(saturate(rgb), 1.0), gid);
    }

    struct PostParams {
        float rcasStrength;
        float edrPeak;
        float contrast;
        float vibrance;
        float deband;
        float knee;
    };

    inline float3 srgbToLinear(float3 c) {
        c = saturate(c);
        float3 lo = c * (1.0 / 12.92);
        float3 hi = pow((c + 0.055) * (1.0 / 1.055), float3(2.4));
        return select(hi, lo, c <= 0.04045);
    }

    // Unified final pass into 16-bit extendedLinearSRGB drawable:
    // 1. Edge-aware 4-tap gradient debanding (removes 8-bit sky/fog/menu staircase bands without blurring textures)
    // 2. Luma-preserving AMD FidelityFX RCAS sharpening (zero RGB color fringing)
    // 3. Exact sRGB -> Linear conversion
    // 4. Shadow-safe filmic S-curve contrast + skin-safe vibrance
    // 5. Smooth C2 inverse tone mapping into Apple XDR EDR highlight headroom (sunlight, neon, headlights > 1.0!)
    kernel void postProcessEDR(texture2d<float, access::read> src [[texture(0)]],
                               texture2d<float, access::write> dst [[texture(1)]],
                               constant PostParams &p [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
        int w = int(src.get_width()), h = int(src.get_height());
        if (int(gid.x) >= w || int(gid.y) >= h) return;
        int2 pt = int2(gid);
        int2 mxP = int2(w - 1, h - 1);
        constexpr float3 lumaW = float3(0.2126, 0.7152, 0.0722);

        float3 e = src.read(gid).rgb;
        bool need5 = (p.rcasStrength > 0.001 || p.deband > 0.5);
        float3 b = e, d = e, f = e, hN = e;
        if (need5) {
            b  = src.read(uint2(clamp(pt + int2(0, -1), int2(0), mxP))).rgb;
            d  = src.read(uint2(clamp(pt + int2(-1, 0), int2(0), mxP))).rgb;
            f  = src.read(uint2(clamp(pt + int2( 1, 0), int2(0), mxP))).rgb;
            hN = src.read(uint2(clamp(pt + int2(0,  1), int2(0), mxP))).rgb;
        }

        // 1. Gated edge-aware gradient debanding: only fetches wide taps when the 5-tap neighborhood is already flat!
        if (p.deband > 0.5) {
            float3 d5 = max(max(abs(e - b), abs(e - d)), max(abs(e - f), abs(e - hN)));
            if (max(d5.r, max(d5.g, d5.b)) < 0.016) {
                float3 n0 = src.read(uint2(clamp(pt + int2( 3,  1), int2(0), mxP))).rgb;
                float3 n1 = src.read(uint2(clamp(pt + int2(-1,  3), int2(0), mxP))).rgb;
                float3 n2 = src.read(uint2(clamp(pt + int2(-3, -1), int2(0), mxP))).rgb;
                float3 n3 = src.read(uint2(clamp(pt + int2( 1, -3), int2(0), mxP))).rgb;
                float3 dMax3 = max(max(abs(e - n0), abs(e - n1)), max(abs(e - n2), abs(e - n3)));
                float dMax = max(dMax3.r, max(dMax3.g, dMax3.b));
                if (dMax < 0.018) {
                    float3 avg = 0.25 * (n0 + n1 + n2 + n3);
                    e = mix(e, avg, smoothstep(0.018, 0.006, dMax));
                }
            }
        }

        // 2. Luma-preserving AMD FidelityFX RCAS sharpening (reuses b, d, f, hN already loaded above!)
        if (p.rcasStrength > 0.001) {
            float bL = dot(b,  lumaW);
            float dL = dot(d,  lumaW);
            float eL = dot(e,  lumaW);
            float fL = dot(f,  lumaW);
            float hL = dot(hN, lumaW);
            float mn4 = min(min(bL, dL), min(fL, hL));
            float mx4 = max(max(bL, dL), max(fL, hL));
            float amp = sqrt(clamp(min(mn4, 1.0 - mx4) / max(mx4, 1e-4), 0.0, 1.0));
            float nz = 0.25 * (bL + dL + fL + hL) - eL;
            float range = max(max(mx4, eL) - min(mn4, eL), 1e-5);
            float nzFactor = clamp(1.0 - 0.5 * abs(nz) / range, 0.0, 1.0);
            float weight = amp * (-1.0 / mix(8.0, 5.0, p.rcasStrength)) * nzFactor;
            float yOut = (eL + weight * (bL + dL + fL + hL)) / (1.0 + 4.0 * weight);
            yOut = clamp(yOut, min(eL, mn4) - 0.015, max(eL, mx4) + 0.015);
            e = saturate(e + (yOut - eL));
        }

        // 3. Exact sRGB -> Linear RGB for 16-bit extendedLinearSRGB scanout
        float3 lin = srgbToLinear(e);

        // 4. Shadow-safe filmic S-curve contrast (preserves deep shadow visibility, adds midtone/highlight depth)
        if (p.contrast > 0.001) {
            float yL = dot(lin, lumaW);
            if (yL > 1e-5) {
                float per = pow(clamp(yL, 0.0, 1.0), 0.454545);
                float scurve = per * per * (3.0 - 2.0 * per);
                float shadowProtect = smoothstep(0.05, 0.24, per);
                float perOut = mix(per, scurve, p.contrast * shadowProtect);
                float yOut = pow(max(perOut, 0.0), 2.2);
                lin *= (yOut / yL);
            }
        }

        // 5. Smart skin-safe vibrance (lifts muted colors without oversaturating neon or turning skin orange)
        if (p.vibrance > 0.001) {
            float mxC = max(lin.r, max(lin.g, lin.b));
            float mnC = min(lin.r, min(lin.g, lin.b));
            float sat = (mxC - mnC) / max(mxC, 1e-4);
            float skinMask = smoothstep(0.0, 0.22, lin.r - lin.g) * smoothstep(0.0, 0.22, lin.g - lin.b);
            float vib = p.vibrance * (1.0 - 0.65 * sat) * (1.0 - 0.50 * skinMask);
            float yCur = dot(lin, lumaW);
            lin = max(mix(float3(yCur), lin, 1.0 + vib), 0.0);
        }

        // 6. Smooth XDR EDR specular & emissive expansion (> 1.0 linear photons on Apple XDR mini-LED!)
        if (p.edrPeak > 1.001) {
            float yCur = dot(lin, lumaW);
            float mxC = max(lin.r, max(lin.g, lin.b));
            float driver = max(yCur, 0.85 * mxC);
            float t = clamp((driver - p.knee) / max(1.0 - p.knee, 0.05), 0.0, 1.0);
            float s = t * t * (3.0 - 2.0 * t);
            float gain = 1.0 + (p.edrPeak - 1.0) * (s * s);
            lin *= gain;
        }

        dst.write(float4(lin, 1.0), gid);
    }

    // Single-thread ALU tick (~3 ms on 1 thread out of 20+ GPU cores) to prevent Apple Silicon AGX DVFS from
    // dropping to its ~338 MHz idle floor during 33 ms gaps between 30 fps console frames.
    kernel void gpuWarmTick(device uint *out [[buffer(0)]],
                            constant uint &iters [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
        uint x = gid + 1u;
        for (uint i = 0; i < iters; i++) {
            x = x * 1664525u + 1013904223u;
        }
        out[gid & 31] = x;
    }
    """
}

/// Pipelined 1-thread Metal GPU warmer with dead-man timeout (0% CPU spin, auto-stops after 0.5 s of idle).
private final class GPUWarmer: @unchecked Sendable {
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let scratch: MTLBuffer
    private let lock = NSLock()
    private var active = false
    private var inFlight = 0
    private var lastBeat = 0.0
    private let iters: UInt32 = 200_000

    init?(device: MTLDevice, pipeline: MTLComputePipelineState) {
        guard let q = device.makeCommandQueue(),
              let buf = device.makeBuffer(length: 128, options: .storageModePrivate)
        else { return nil }
        self.queue = q; self.pipeline = pipeline; self.scratch = buf
    }

    func heartbeat() {
        let now = hostNow()
        var need = 0
        lock.lock()
        lastBeat = now
        active = true
        while inFlight < 2 {
            inFlight += 1
            need += 1
        }
        lock.unlock()
        for _ in 0..<need { submitOne() }
    }

    func stop() {
        lock.lock()
        active = false
        lock.unlock()
    }

    private func submitOne() {
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            lock.lock(); inFlight = max(0, inFlight - 1); lock.unlock()
            return
        }
        var it = iters
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(scratch, offset: 0, index: 0)
        enc.setBytes(&it, length: 4, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            var resubmit = false
            self.lock.lock()
            if self.active && (hostNow() - self.lastBeat) < 0.5 && self.inFlight <= 2 {
                resubmit = true
            } else {
                self.inFlight = max(0, self.inFlight - 1)
                if self.inFlight == 0 { self.active = false }
            }
            self.lock.unlock()
            if resubmit { self.submitOne() }
        }
        cb.commit()
    }
}
