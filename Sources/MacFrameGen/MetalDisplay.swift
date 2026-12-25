import CoreGraphics
import CoreVideo
import Foundation
import Metal
import MetalFX
import QuartzCore

/// Zero-copy low-latency `CAMetalLayer` presenter with integrated MetalFX spatial upscaling.
///
/// Replaces `AVSampleBufferDisplayLayer` + intermediate BGRA `CVPixelBufferPool`: converts incoming NV12
/// frames directly on the GPU and writes MetalFX output straight into the layer's drawable texture (using
/// `maximumDrawableCount = 2` so CoreAnimation cannot queue frames behind the display).
final class MetalDisplay {
    let layer = CAMetalLayer()

    private let dev: MTLDevice
    private let queue: MTLCommandQueue
    private var cache: CVMetalTextureCache?
    private let pNV12ToRGB: MTLComputePipelineState
    private let pNV12Scaled: MTLComputePipelineState

    private var scaler: MTLFXSpatialScaler?
    private var midTex: MTLTexture?
    private var fallbackOutTex: MTLTexture?
    private var scalerKey = ""
    private var directDrawableScaleSupported = true

    private let lock = NSLock()
    private var targetW = 1920, targetH = 1080
    private var lastGpuMs = 0.0

    var lastRenderMs: Double {
        lock.lock(); defer { lock.unlock() }
        return lastGpuMs
    }

    init?() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { return nil }
        dev = d; queue = q
        CVMetalTextureCacheCreate(nil, nil, d, nil, &cache)
        guard let lib = try? d.makeLibrary(source: MetalDisplay.shader, options: nil),
              let f1 = lib.makeFunction(name: "nv12ToRGB"),
              let f2 = lib.makeFunction(name: "nv12ToRGBScaled"),
              let p1 = try? d.makeComputePipelineState(function: f1),
              let p2 = try? d.makeComputePipelineState(function: f2)
        else { return nil }
        pNV12ToRGB = p1; pNV12Scaled = p2

        layer.device = d
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = false          // allows compute + MetalFX to write directly into drawable.texture
        layer.maximumDrawableCount = 2         // caps swapchain queue to lowest possible latency (verified -4.3 ms vs 3)
        layer.presentsWithTransaction = false
        layer.displaySyncEnabled = true
        layer.allowsNextDrawableTimeout = false
        layer.colorspace = CGColorSpace(name: CGColorSpace.itur_709)
        layer.contentsGravity = .resizeAspect
        layer.backgroundColor = CGColor.black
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

    /// Presents an NV12 `CVPixelBuffer` directly to `CAMetalLayer`, running MetalFX spatial upscaling on the fly
    /// when `upscale` is enabled and the drawable is larger than the source frame.
    ///
    /// Non-blocking: submits to Metal in ~0.15 ms CPU and returns immediately while the GPU renders and scans out.
    /// Calls `onComplete(gpuMs, finishedAtHostTime)` when the GPU finishes rendering the drawable.
    /// Returns `(presented, usedUpscaler)`.
    @discardableResult
    func present(_ pb: CVPixelBuffer, upscale: Bool, onComplete: ((Double, Double) -> Void)? = nil) -> (presented: Bool, upscaled: Bool) {
        autoreleasepool {
            guard let drawable = layer.nextDrawable() else { return (false, false) }
            let dstTex = drawable.texture
            let outW = dstTex.width, outH = dstTex.height
            let srcW = CVPixelBufferGetWidth(pb), srcH = CVPixelBufferGetHeight(pb)
            guard srcW > 0, srcH > 0, outW > 0, outH > 0,
                  let (kY, yT) = tex(pb, plane: 0, .r8Unorm),
                  let (kC, cT) = tex(pb, plane: 1, .rg8Unorm),
                  let cb = queue.makeCommandBuffer()
            else { return (false, false) }

            let wantScale = upscale && outW > srcW && outH > srcH && MTLFXSpatialScalerDescriptor.supportsDevice(dev)
            var usedScale = false
            // Auto-detect BT.601 (e.g. open-ms2130 RGB->YCbCr) vs BT.709 (consoles) per frame!
            var isBT601: Int32 = 0
            if let mat = CVBufferCopyAttachment(pb, kCVImageBufferYCbCrMatrixKey, nil) {
                if CFEqual(mat, kCVImageBufferYCbCrMatrix_ITU_R_601_4) { isBT601 = 1 }
            }

            if wantScale, let sc = ensureScaler(inW: srcW, inH: srcH, outW: outW, outH: outH), let mid = midTex {
                if let enc = cb.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(pNV12ToRGB)
                    enc.setTexture(yT, index: 0); enc.setTexture(cT, index: 1); enc.setTexture(mid, index: 2)
                    enc.setBytes(&isBT601, length: 4, index: 0)
                    dispatch(enc, pNV12ToRGB, srcW, srcH)
                    enc.endEncoding()
                }
                let canDirect = directDrawableScaleSupported && dstTex.usage.contains(sc.outputTextureUsage)
                sc.colorTexture = mid
                sc.inputContentWidth = srcW
                sc.inputContentHeight = srcH
                if canDirect {
                    sc.outputTexture = dstTex
                    sc.encode(commandBuffer: cb)
                } else if let fb = ensureFallbackOut(w: outW, h: outH, usage: sc.outputTextureUsage) {
                    sc.outputTexture = fb
                    sc.encode(commandBuffer: cb)
                    if let blit = cb.makeBlitCommandEncoder() {
                        blit.copy(from: fb, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                                  sourceSize: MTLSize(width: outW, height: outH, depth: 1),
                                  to: dstTex, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin())
                        blit.endEncoding()
                    }
                }
                usedScale = true
            } else {
                if let enc = cb.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(pNV12Scaled)
                    enc.setTexture(yT, index: 0); enc.setTexture(cT, index: 1); enc.setTexture(dstTex, index: 2)
                    enc.setBytes(&isBT601, length: 4, index: 0)
                    dispatch(enc, pNV12Scaled, outW, outH)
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
        scaler = s; midTex = m; fallbackOutTex = nil; scalerKey = k
        return s
    }

    private func ensureFallbackOut(w: Int, h: Int, usage: MTLTextureUsage) -> MTLTexture? {
        if let fb = fallbackOutTex, fb.width == w, fb.height == h { return fb }
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        td.usage = [usage, .shaderRead]
        td.storageMode = .private
        fallbackOutTex = dev.makeTexture(descriptor: td)
        return fallbackOutTex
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

    // Video-range NV12 -> BGRA at 1:1 resolution (supports both BT.709 consoles and BT.601 open-ms2130!)
    kernel void nv12ToRGB(texture2d<float, access::read> yT [[texture(0)]],
                          texture2d<float, access::sample> cT [[texture(1)]],
                          texture2d<float, access::write> o [[texture(2)]],
                          constant int &isBT601 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
        uint ow = o.get_width(), oh = o.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        float y = (yT.read(gid).r - 16.0 / 255.0) * (255.0 / 219.0);
        float2 uv = (float2(gid) + 0.5) / float2(ow, oh);
        float2 c = (cT.sample(s, uv).rg - 128.0 / 255.0) * (255.0 / 224.0);
        float3 rgb = (isBT601 != 0)
            ? float3(y + 1.4020 * c.y, y - 0.3441 * c.x - 0.7141 * c.y, y + 1.7720 * c.x)
            : float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
        o.write(float4(saturate(rgb), 1.0), gid);
    }

    // Video-range NV12 -> BGRA with hardware bilinear scaling directly into drawable (BT.709 or BT.601)
    kernel void nv12ToRGBScaled(texture2d<float, access::sample> yT [[texture(0)]],
                                texture2d<float, access::sample> cT [[texture(1)]],
                                texture2d<float, access::write> o [[texture(2)]],
                                constant int &isBT601 [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
        uint ow = o.get_width(), oh = o.get_height();
        if (gid.x >= ow || gid.y >= oh) return;
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / float2(ow, oh);
        float y = (yT.sample(s, uv).r - 16.0 / 255.0) * (255.0 / 219.0);
        float2 c = (cT.sample(s, uv).rg - 128.0 / 255.0) * (255.0 / 224.0);
        float3 rgb = (isBT601 != 0)
            ? float3(y + 1.4020 * c.y, y - 0.3441 * c.x - 0.7141 * c.y, y + 1.7720 * c.x)
            : float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
        o.write(float4(saturate(rgb), 1.0), gid);
    }
    """
}
