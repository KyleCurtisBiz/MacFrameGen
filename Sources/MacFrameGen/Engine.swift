import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

enum FrameGenMode: String, CaseIterable {
    /// Pure-Metal bidirectional interpolation (30 -> 60 fps, ~19 ms app delay, zero overshoot/rubber-banding).
    case metalInterp2x = "metal60"
    /// Pure-Metal bidirectional 120 Hz interpolation (30 -> 120 or 60 -> 120 fps, zero overshoot/rubber-banding).
    case metalInterp4x = "metal120"
    /// Zero-hold-back Pure-Metal frame prediction (30 -> 60 fps, ~0.8 ms real-frame app delay).
    case predict2x = "predict"
    /// Zero-hold-back Pure-Metal 120 Hz prediction (30 -> 120 fps or 60 -> 120 fps, ~1.5 ms real-frame app delay).
    case predict4x = "predict120"
    /// Apple VideoToolbox frame interpolation (30 -> 60 fps, holds real frame ~27-30 ms).
    case interpolate = "interp"

    var label: String {
        switch self {
        case .metalInterp2x: return "Smooth 60 fps (Metal Interp)"
        case .metalInterp4x: return "Smooth 120 fps (Metal Interp)"
        case .predict2x: return "Predict 60 fps (Zero Lag)"
        case .predict4x: return "Predict 120 fps (Zero Lag)"
        case .interpolate: return "Interpolate 60 fps (Apple)"
        }
    }
    var shortTag: String {
        switch self {
        case .metalInterp2x: return "metal60"
        case .metalInterp4x: return "metal120"
        case .predict2x: return "pred2x"
        case .predict4x: return "pred4x"
        case .interpolate: return "interp"
        }
    }
    var next: FrameGenMode {
        switch self {
        case .metalInterp2x: return .metalInterp4x
        case .metalInterp4x: return .predict2x
        case .predict2x: return .predict4x
        case .predict4x: return .interpolate
        case .interpolate: return .metalInterp2x
        }
    }
}

/// The pipeline: takes captured frames, drops repeats, generates extra frames (via zero-hold-back Metal prediction
/// or Apple's interpolator), upscales directly into `CAMetalLayer`, and hands frames to the display evenly spaced.
final class Engine {
    let display: MetalDisplay
    let captureQueue = DispatchQueue(label: "macframegen.capture", qos: .userInteractive)
    private let showQ = DispatchQueue(label: "macframegen.show", qos: .userInteractive)

    /// The size frames are processed at.
    private(set) var width = 0
    private(set) var height = 0

    // Switches, safe to flip while running (synchronized via cfgLock).
    private var cfgLock = os_unfair_lock()
    private var _genOn = true
    private var _mode: FrameGenMode = .predict2x
    private var _upscaler: UpscalerMode = .neuralSharp
    private var _hdrMode: HDRMode = .balanced
    private var _evenPacing = true
    private var _turbo = true
    private var _windowVisible = true

    var genOn: Bool {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _genOn }
        set { os_unfair_lock_lock(&cfgLock); _genOn = newValue; os_unfair_lock_unlock(&cfgLock) }
    }
    var mode: FrameGenMode {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _mode }
        set { os_unfair_lock_lock(&cfgLock); _mode = newValue; os_unfair_lock_unlock(&cfgLock) }
    }
    var upscaler: UpscalerMode {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _upscaler }
        set { os_unfair_lock_lock(&cfgLock); _upscaler = newValue; os_unfair_lock_unlock(&cfgLock) }
    }
    var hdrMode: HDRMode {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _hdrMode }
        set { os_unfair_lock_lock(&cfgLock); _hdrMode = newValue; os_unfair_lock_unlock(&cfgLock) }
    }
    var upscaleOn: Bool { upscaler.isActive }
    /// Only applies to Interpolation mode: shows every real frame a fixed delay after capture and puts the
    /// interpolated frame halfway before it. Prediction mode ALWAYS shows real frames immediately (~1.5 ms).
    var evenPacing: Bool {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _evenPacing }
        set { os_unfair_lock_lock(&cfgLock); _evenPacing = newValue; os_unfair_lock_unlock(&cfgLock) }
    }
    /// Keeps the Apple Silicon GPU at peak P-state via a 1-thread Metal warmer (0% CPU spin, auto-stops when idle).
    /// Prevents AGX DVFS from downclocking ~4.5x during 33 ms gaps between 30 fps frames, slashing MetalFX from
    /// 2.7 ms -> 0.55 ms, Predict 2x from 7.6 ms -> 1.9 ms, Predict 4x from 13.4 ms -> 3.4 ms, and Apple VT from 15 ms -> 8.9 ms.
    var turbo: Bool {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _turbo }
        set {
            os_unfair_lock_lock(&cfgLock); _turbo = newValue; os_unfair_lock_unlock(&cfgLock)
            if !newValue { display.stopWarmGPU() }
        }
    }
    /// False while the window is minimized, hidden, or on another Space: pauses GPU warming, prediction, and
    /// drawable acquisition so minimized windows never burn GPU power or pile up queued frames.
    var windowVisible: Bool {
        get { os_unfair_lock_lock(&cfgLock); defer { os_unfair_lock_unlock(&cfgLock) }; return _windowVisible }
        set {
            os_unfair_lock_lock(&cfgLock); _windowVisible = newValue; os_unfair_lock_unlock(&cfgLock)
            if !newValue { display.stopWarmGPU() }
        }
    }
    private var latencyActivity: NSObjectProtocol?

    let generator = FrameGenerator()
    let predictor: FramePredictor
    private var repeats = RepeatDetector()
    private var card: CardSource?

    private var prev: CVPixelBuffer?, prevArrive = 0.0, prevCap = 0.0
    private var predictorWarm = false        // tracks whether predictor temporal/HUD state matches recent frames
    private var interval = 1.0 / 30.0        // smoothed time between real frames
    private var latency = 0.050              // fixed capture-to-show delay for interpolation mode (seconds)
    private var readyHist: [Double] = []
    private var readyEst = 0.025             // recent capture-to-"frames ready" time for interpolation mode
    private var interpLeadHist: [Double] = [] // rolling wall time from ingest -> mid ready for Metal Interp
    private var genGpuEst = 0.0018           // smoothed GPU duration of optical flow + Mid(A,B) for zero-sync pacing
    private var lastGenDoneAt = 0.0          // host time when the latest async gen command buffer finished on GPU
    private var lastSched = 0.0
    private var interpolatorReady = false

    // Monotonic epoch incremented on every real frame in Prediction mode so stale predicted timers never fire late.
    private var epochLock = os_unfair_lock()
    private var showEpoch: UInt64 = 0

    // Statistics for the current second, guarded by `lock`.
    private let lock = NSLock()
    private var nReal = 0, nGen = 0, nShown = 0, nFail = 0, nLateGen = 0, nArrived = 0, nDropDraw = 0
    private var brightness = 0.0
    private var genMs: [Double] = [], delayMs: [Double] = [], showGaps: [Double] = [], upMs: [Double] = [], arriveMs: [Double] = []
    private var lastShown = 0.0

    /// Optional per-frame CSV for offline analysis (see scripts/analyze-frames.py).
    var frameLog: FileHandle?
    private var logBuf = "", logLines = 0
    private var probe: OutputProbe?
    private var probeTimes: [Double] = [], probeHanded = 0

    init(display: MetalDisplay, predictor: FramePredictor) {
        self.display = display
        self.predictor = predictor
    }

    /// The window's content size in real pixels; MetalDisplay renders directly at this size.
    func setOutputPixels(_ w: Int, _ h: Int) { display.setDrawableSize(width: w, height: h) }

    // MARK: Sources

    /// Starts reading from a capture device. Stops whatever was running before.
    func start(card c: CardSource, device: AVCaptureDevice) throws {
        stop()
        guard let f = CardSource.bestFormat(for: device) else { throw EngineError("\(device.localizedName) offers no usable video mode") }
        let k = min(1.0, min(Double(FrameGenerator.maxWidth) / Double(f.width), Double(FrameGenerator.maxHeight) / Double(f.height)))
        try configure(width: max(64, Int(Double(f.width) * k) / 2 * 2), height: max(64, Int(Double(f.height) * k) / 2 * 2))
        try c.start(device: device, format: f, width: width, height: height, queue: captureQueue, engine: self)
        card = c
    }

    func stop() {
        card?.stop(); card = nil
        synthTimer?.cancel(); synthTimer = nil
        display.stopWarmGPU()
        if let act = latencyActivity {
            ProcessInfo.processInfo.endActivity(act)
            latencyActivity = nil
        }
        bumpEpoch()
    }

    /// Configures the pipeline for a frame size and clears temporal state from any previous source.
    func configure(width w: Int, height h: Int) throws {
        ingestLock.lock(); defer { ingestLock.unlock() }
        bumpEpoch()
        prev = nil; predictorWarm = false; lastSched = 0; readyHist.removeAll(); interpLeadHist.removeAll(); repeats.reset()
        generator.stop(); interpolatorReady = false
        if latencyActivity == nil {
            latencyActivity = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .latencyCritical],
                reason: "Live low-latency console frame generation"
            )
        }

        let ew = max(64, w / 2 * 2), eh = max(64, h / 2 * 2)
        guard predictor.start(width: ew, height: eh) else {
            throw EngineError("could not initialize Metal frame predictor for \(ew)x\(eh)")
        }
        width = predictor.width
        height = predictor.height

        if mode == .interpolate {
            guard ensureInterpolator() else {
                throw EngineError("Apple's frame interpolator would not accept \(width)x\(height)")
            }
        }
    }

    private func ensureInterpolator() -> Bool {
        if interpolatorReady && generator.width == width && generator.height == height { return true }
        guard FrameGenerator.isSupported, width <= FrameGenerator.maxWidth, height <= FrameGenerator.maxHeight else { return false }
        interpolatorReady = generator.start(width: width, height: height)
        if interpolatorReady && (generator.width != width || generator.height != height) {
            width = generator.width; height = generator.height
            _ = predictor.start(width: width, height: height)
        }
        return interpolatorReady
    }

    var synthTimer: DispatchSourceTimer?

    // MARK: Input

    private let ingestLock = NSLock()

    /// Entry point for every captured frame. `captured` is its capture time on the host clock.
    ///
    /// Runs directly on the high-priority capture queue with zero CPU spinning. When `turbo` is enabled, a
    /// pipelined 1-thread Metal warmer holds the GPU out of idle DVFS sleep across 33 ms inter-frame gaps.
    func submit(_ pb: CVPixelBuffer, _ captured: Double) {
        let vis = windowVisible
        if turbo && vis && (genOn || upscaleOn) {
            display.warmGPU()
        } else if !vis {
            display.stopWarmGPU()
        }
        ingestLock.lock()
        ingest(pb, captured, visible: vis)
        ingestLock.unlock()
    }

    @discardableResult
    private func bumpEpoch() -> UInt64 {
        os_unfair_lock_lock(&epochLock); showEpoch &+= 1; let e = showEpoch; os_unfair_lock_unlock(&epochLock)
        return e
    }
    private func currentEpoch() -> UInt64 {
        os_unfair_lock_lock(&epochLock); let e = showEpoch; os_unfair_lock_unlock(&epochLock)
        return e
    }

    private var nRealTotal = 0
    private static func meanBrightness(_ a: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(a, .readOnly); defer { CVPixelBufferUnlockBaseAddress(a, .readOnly) }
        guard let r = CVPixelBufferGetBaseAddressOfPlane(a, 0) else { return 0 }
        let p = r.assumingMemoryBound(to: UInt8.self), st = CVPixelBufferGetBytesPerRowOfPlane(a, 0)
        let w = CVPixelBufferGetWidthOfPlane(a, 0), h = CVPixelBufferGetHeightOfPlane(a, 0)
        var sum = 0, n = 0, y = 8
        while y < h { var x = 8; while x < w { sum += Int(p[y * st + x]); n += 1; x += 16 }; y += 16 }
        return n == 0 ? 0 : Double(sum) / Double(n)
    }

    func newSourceBuffer() -> CVPixelBuffer? { predictor.newBuffer() }
    func copySourceBuffer(_ src: CVPixelBuffer) -> CVPixelBuffer? { predictor.copy(src) }

    private func interpLead(after elapsed: Double) -> Double {
        if elapsed > 0, elapsed < 0.02 {
            interpLeadHist.append(elapsed)
            if interpLeadHist.count > 30 { interpLeadHist.removeFirst() }
        }
        guard interpLeadHist.count >= 5 else { return min(max(elapsed + 0.0003, 0.0018), 0.0035) }
        let v = interpLeadHist.sorted()
        let p90 = v[min(v.count - 1, Int(Double(v.count) * 0.90))]
        return min(max(p90 + 0.00035, 0.0014), 0.0040)
    }

    private func ingest(_ pb: CVPixelBuffer, _ captured: Double, visible: Bool) {
        let now = hostNow()
        lock.lock(); nArrived += 1; lock.unlock()
        if !visible {
            // Window is minimized/hidden/off-Space: skip GPU work and drawable waits so we burn 0W and never leak queued buffers.
            predictorWarm = false
            prev = nil
            return
        }
        let cap = (captured > 0 && captured <= now && now - captured < 0.25) ? captured : now
        let diff = prev.map { RepeatDetector.difference($0, pb) } ?? 255
        if prev != nil { repeats.learn(diff) }
        let isRepeat = (prev != nil && diff < repeats.threshold)
        if isRepeat, cap - prevCap < repeats.maxHold {
            record("A,D,%.4f,%.4f,%.2f\n", now, cap, diff)
            return
        }

        let activeMode = mode
        let useGen = genOn
        let gap = prev == nil ? 0 : cap - prevCap
        // Only update the smoothed game frame interval from genuinely new frames, never from forced maxHold
        // timeout refreshes on a still/paused screen (otherwise interval drifts from 33.3 ms to 50 ms!).
        if prev != nil, !isRepeat, gap > 0.004, gap < 0.2 { interval = interval * 0.8 + gap * 0.2 }

        // PATH B1 FAST-FUSE: When native YUY2 (`yuvs`/`2vuy`) arrives in Metal Interp mode and we will
        // run optical flow, fuse YUY2->NV12 directly into the optical flow command buffer (eliminating
        // a full CPU-GPU sync bubble on every capture frame!).
        let srcFmt = CVPixelBufferGetPixelFormatType(pb)
        let isPackedYUY2 = (srcFmt == kCVPixelFormatType_422YpCbCr8_yuvs || srcFmt == kCVPixelFormatType_422YpCbCr8)
        let isCut = diff > 42.0
        let canFuseYUY2 = useGen
            && (activeMode == .metalInterp2x || activeMode == .metalInterp4x)
            && isPackedYUY2
            && prev != nil && !isCut && !isRepeat && gap < 0.12
            && (activeMode == .metalInterp2x ? gap > 0.022 : gap >= 0.011)

        let cur: CVPixelBuffer
        let fusedRaw: CVPixelBuffer?
        if canFuseYUY2, let dst = predictor.newBuffer() {
            cur = dst
            fusedRaw = pb
        } else {
            // Copy (or GPU-convert native YUY2 -> NV12 in 0.07 ms) into a private Metal-compatible NV12 buffer so
            // the capture driver can immediately recycle its pool buffer.
            guard let nv12 = predictor.copy(pb) else { return }
            if useGen && activeMode == .interpolate && ensureInterpolator(), let gBuf = generator.copy(nv12) {
                cur = gBuf
                tagBT709(cur)
            } else {
                cur = nv12
            }
            fusedRaw = nil
        }

        let wantBright = (nRealTotal % 15 == 0)
        nRealTotal += 1
        let brightPre = (wantBright && fusedRaw == nil) ? Engine.meanBrightness(cur) : -1
        lock.lock(); nReal += 1; arriveMs.append((now - cap) * 1000); if brightPre >= 0 { brightness = brightPre }; lock.unlock()
        record("A,R,%.4f,%.4f,%.2f\n", now, cap, diff)

        // PATH A: Frame generation OFF -> present real frame immediately (~1.5 ms app delay).
        if !useGen {
            let epoch = bumpEpoch()
            predictorWarm = false
            prev = cur; prevArrive = now; prevCap = cap
            showQ.async {
                guard epoch == self.currentEpoch() else { return }
                self.show(cur, capturedAt: cap, kind: "R")
            }
            return
        }

        // PATH B1: PURE-METAL BIDIRECTIONAL INTERPOLATION (60 fps or 120 fps, zero overshoot / zero ADS rubber-band!)
        // Interpolates strictly BETWEEN real Frame A and real Frame B (~1.7 ms GPU -> ~18.5 ms app delay at 60 fps).
        if activeMode == .metalInterp2x || activeMode == .metalInterp4x {
            let epoch = bumpEpoch()
            let p = prev
            prev = cur; prevArrive = now; prevCap = cap

            if gap >= 0.12 {
                predictor.resetTemporalState()
                predictorWarm = false
                showQ.async {
                    guard epoch == self.currentEpoch() else { return }
                    self.show(cur, capturedAt: cap, kind: "R")
                }
                return
            }
            if !predictorWarm {
                predictor.resetTemporalState()
                predictorWarm = true
            }
            let stepInt = min(max(interval, 1.0 / 120.0), 1.0 / 15.0)
            guard let p, !isCut, !isRepeat else {
                showQ.async {
                    guard epoch == self.currentEpoch() else { return }
                    self.show(cur, capturedAt: cap, kind: "R")
                }
                return
            }

            if activeMode == .metalInterp2x {
                guard gap > 0.022 else {
                    showQ.async {
                        guard epoch == self.currentEpoch() else { return }
                        self.show(cur, capturedAt: cap, kind: "R")
                    }
                    return
                }
                // Zero-sync GPU pipelining: enqueue optical flow + Mid(A,B) on the shared Metal queue and immediately
                // enqueue Mid's Neural 4K + XDR pass right behind it (0.0 ms CPU wakeup / timer bubble!).
                let mid = predictor.interpolateSingleAsync(previous: p, current: cur, alpha: 0.5, isSceneCut: false, rawYUY2Current: fusedRaw) { [weak self] gpuSec, doneAt in
                    guard let self else { return }
                    let bright = (wantBright && fusedRaw != nil) ? Engine.meanBrightness(cur) : -1
                    self.lock.lock()
                    self.genMs.append(gpuSec * 1000)
                    self.lastGenDoneAt = doneAt
                    if gpuSec > 0.0005 && gpuSec < 0.015 {
                        self.genGpuEst = self.genGpuEst * 0.8 + gpuSec * 0.2
                    }
                    if bright >= 0 { self.brightness = bright }
                    self.lock.unlock()
                }
                if let mid {
                    lock.lock()
                    nGen += 1
                    let genEst = min(max(genGpuEst, 0.0012), 0.0032)
                    lock.unlock()
                    // Submit Mid immediately on showQ so MPSGraph encodes on CPU while optical flow runs on GPU!
                    showQ.async {
                        guard epoch == self.currentEpoch() else { return }
                        self.show(mid, capturedAt: nil, due: now + genEst, kind: "G", pipelinedAfterGen: true)
                    }
                    // Schedule Real B exactly half a game frame after Mid starts on GPU -> locked 16.67 ms spacing!
                    showAt(cur, now + genEst + stepInt * 0.5, capturedAt: cap, kind: "R", epoch: epoch)
                } else {
                    lock.lock(); nFail += 1; lock.unlock()
                    let showBuf = (fusedRaw.flatMap { predictor.copy($0) }) ?? cur
                    prev = showBuf
                    showQ.async {
                        guard epoch == self.currentEpoch() else { return }
                        self.show(showBuf, capturedAt: cap, kind: "R")
                    }
                }
            } else {
                if gap >= 0.022 {
                    let alphas: [Float] = [0.25, 0.50, 0.75]
                    var tBase = 0.0
                    let res = predictor.interpolateMulti(previous: p, current: cur, alphas: alphas, isSceneCut: false, rawYUY2Current: fusedRaw) { idx, mid in
                        if idx == 0 {
                            let finish0 = hostNow()
                            let lead = self.interpLead(after: finish0 - now)
                            tBase = max(finish0, now + lead)
                            self.showAt(mid, tBase, capturedAt: nil, kind: "G", epoch: epoch)
                        } else {
                            let want = tBase + stepInt * Double(idx) * 0.25
                            if hostNow() > want + 0.001 { self.lock.lock(); self.nLateGen += 1; self.lock.unlock() }
                            self.showAt(mid, want, capturedAt: nil, kind: "G", epoch: epoch)
                        }
                    }
                    if wantBright && fusedRaw != nil {
                        let b = Engine.meanBrightness(cur)
                        lock.lock(); brightness = b; lock.unlock()
                    }
                    lock.lock()
                    genMs.append(res.seconds * 1000)
                    nGen += res.count
                    if res.count < alphas.count { nFail += (alphas.count - res.count) }
                    lock.unlock()
                    if res.count > 0 {
                        showAt(cur, tBase + stepInt * 0.75, capturedAt: cap, kind: "R", epoch: epoch)
                    } else {
                        let showBuf = (fusedRaw.flatMap { predictor.copy($0) }) ?? cur
                        prev = showBuf
                        showQ.async {
                            guard epoch == self.currentEpoch() else { return }
                            self.show(showBuf, capturedAt: cap, kind: "R")
                        }
                    }
                } else if gap >= 0.011 {
                    let r = predictor.interpolateSingle(previous: p, current: cur, alpha: 0.5, isSceneCut: false, rawYUY2Current: fusedRaw)
                    let finish = hostNow()
                    let lead = interpLead(after: finish - now)
                    if wantBright && fusedRaw != nil {
                        let b = Engine.meanBrightness(cur)
                        lock.lock(); brightness = b; lock.unlock()
                    }
                    lock.lock(); genMs.append(r.seconds * 1000); if r.frame == nil { nFail += 1 } else { nGen += 1 }; lock.unlock()
                    if let mid = r.frame {
                        let tMid = max(finish, now + lead)
                        showAt(mid, tMid, capturedAt: nil, kind: "G", epoch: epoch)
                        showAt(cur, tMid + stepInt * 0.5, capturedAt: cap, kind: "R", epoch: epoch)
                    } else {
                        showQ.async {
                            guard epoch == self.currentEpoch() else { return }
                            self.show(cur, capturedAt: cap, kind: "R")
                        }
                    }
                } else {
                    showQ.async {
                        guard epoch == self.currentEpoch() else { return }
                        self.show(cur, capturedAt: cap, kind: "R")
                    }
                }
            }
            return
        }

        // PATH B2: ZERO-HOLD-BACK PURE-METAL PREDICTION (2x 60 fps or 4x 120 fps)!
        if activeMode == .predict2x || activeMode == .predict4x {
            // 1. Cancel any stale predicted frames from the previous real frame, then present `cur` IMMEDIATELY
            //    with exclusive GPU priority so optical flow never contends with the real frame's MetalFX render!
            let epoch = bumpEpoch()
            let tReal = hostNow()
            if activeMode == .predict2x || turbo {
                // Give the real frame's MetalFX pass (~0.55 ms warm / ~1.7 ms cold) exclusive GPU priority before
                // launching optical flow so real frames hit the screen with minimal latency in BOTH 60 & 120 fps!
                let dispDone = DispatchSemaphore(value: 0)
                showQ.async {
                    guard epoch == self.currentEpoch() else { dispDone.signal(); return }
                    self.show(cur, capturedAt: cap, kind: "R", gpuDone: dispDone)
                }
                _ = dispDone.wait(timeout: .now() + .milliseconds(activeMode == .predict2x ? 3 : 2))
            } else {
                // In 120 fps eco mode (cold GPU), overlap real-frame display and flow immediately so frames don't go late.
                showQ.async {
                    guard epoch == self.currentEpoch() else { return }
                    self.show(cur, capturedAt: cap, kind: "R")
                }
            }

            let p = prev
            prev = cur; prevArrive = now; prevCap = cap

            // If there was a long pause (>120 ms), reset temporal HUD/flow state and skip predicting across the gap.
            if gap >= 0.12 {
                predictor.resetTemporalState()
                predictorWarm = false
                return
            }
            // If FG was just toggled ON or switched from Interpolation mode, wipe stale HUD/pyramid/flow state
            // before predicting so we never compare against frames from seconds earlier!
            if !predictorWarm {
                predictor.resetTemporalState()
                predictorWarm = true
            }
            guard let p else { return }

            let isCut = diff > 42.0
            let stepInt = min(max(interval, 1.0 / 120.0), 1.0 / 15.0)

            if activeMode == .predict2x {
                // 30 fps -> 60 fps (skip if source is already > ~45 fps).
                guard gap > 0.022 else { return }
                let r = predictor.predictSingle(previous: p, current: cur, phase: 0.5, isSceneCut: isCut)
                lock.lock(); genMs.append(r.seconds * 1000); if r.frame == nil { nFail += 1 } else { nGen += 1 }; lock.unlock()
                if let pred = r.frame {
                    let want = tReal + stepInt * 0.5
                    if hostNow() > want + 0.001 { lock.lock(); nLateGen += 1; lock.unlock() }
                    showAt(pred, want, capturedAt: nil, kind: "P", epoch: epoch)
                }
            } else {
                // 120 Hz prediction mode:
                //   - ~30 fps game (gap >= 22 ms): synthesize t = 0.25, 0.50, 0.75 -> 120 fps!
                //   - ~60 fps game (11 ms <= gap < 22 ms): synthesize t = 0.50 -> 120 fps!
                if gap >= 0.022 {
                    let phases: [Float] = [0.25, 0.50, 0.75]
                    let res = predictor.predictMulti(previous: p, current: cur, phases: phases, isSceneCut: isCut) { idx, pred in
                        let want = tReal + stepInt * Double(phases[idx])
                        if hostNow() > want + 0.001 { self.lock.lock(); self.nLateGen += 1; self.lock.unlock() }
                        self.showAt(pred, want, capturedAt: nil, kind: "P", epoch: epoch)
                    }
                    lock.lock()
                    genMs.append(res.seconds * 1000)
                    nGen += res.count
                    if res.count < phases.count { nFail += (phases.count - res.count) }
                    lock.unlock()
                } else if gap >= 0.011 {
                    let r = predictor.predictSingle(previous: p, current: cur, phase: 0.5, isSceneCut: isCut)
                    lock.lock(); genMs.append(r.seconds * 1000); if r.frame == nil { nFail += 1 } else { nGen += 1 }; lock.unlock()
                    if let pred = r.frame {
                        let want = tReal + stepInt * 0.5
                        if hostNow() > want + 0.001 { lock.lock(); nLateGen += 1; lock.unlock() }
                        showAt(pred, want, capturedAt: nil, kind: "P", epoch: epoch)
                    }
                }
            }
            return
        }

        // PATH C: Apple VideoToolbox Frame Interpolation (classic mode, upgraded with zero-copy MetalDisplay).
        predictorWarm = false
        var mid: CVPixelBuffer?
        if let p = prev, gap < 0.12, gap > 0.022, ensureInterpolator(),
           let r = generator.interpolate(previous: p, at: prevArrive, current: cur, at: now) {
            lock.lock(); genMs.append(r.seconds * 1000); if r.frame == nil { nFail += 1 } else { nGen += 1 }; lock.unlock()
            mid = r.frame
        }
        prev = cur; prevArrive = now; prevCap = cap
        if let mid { tagBT709(mid) }

        if evenPacing {
            let half = min(max(interval * 0.5, 1.0 / 240.0), 1.0 / 20.0)
            let ready = hostNow() - cap
            if ready > 0, ready < 0.2 {
                readyHist.append(ready); if readyHist.count > 60 { readyHist.removeFirst() }
                let v = readyHist.sorted(); readyEst = v[min(v.count - 1, Int(Double(v.count) * 0.90))]
            }
            latency += ((readyEst + 0.001 + half) - latency) * 0.1
            var tReal = cap + latency
            var floor = max(hostNow(), lastSched + 0.004)
            if let m = mid {
                let want = tReal - min(gap, 0.1) * 0.5
                if want < floor - 0.001 { lock.lock(); nLateGen += 1; lock.unlock() }
                let tM = max(want, floor)
                showAt(m, tM, capturedAt: nil, kind: "G", epoch: nil)
                floor = tM + 0.004
            }
            tReal = max(tReal, floor)
            showAt(cur, tReal, capturedAt: cap, kind: "R", epoch: nil)
            lastSched = tReal
        } else if let m = mid {
            let step = min(max(interval / 2, 1.0 / 240.0), 1.0 / 30.0)
            showQ.async { self.show(m, capturedAt: nil, kind: "G") }
            showQ.asyncAfter(deadline: .now() + step) { self.show(cur, capturedAt: cap, kind: "R") }
        } else {
            showQ.async { self.show(cur, capturedAt: cap, kind: "R") }
        }
    }

    // MARK: Output

    /// Shows a frame at a given host time, with a strict timer. When `epoch` is set, the frame is skipped if a
    /// newer real frame has already arrived.
    private func showAt(_ buf: CVPixelBuffer, _ when: Double, capturedAt: Double?, kind: String, epoch: UInt64?) {
        let d = when - hostNow()
        if d <= 0.0005 {
            showQ.async {
                if let ep = epoch, ep != self.currentEpoch() { return }
                if kind != "R", epoch != nil, hostNow() > when + 0.006 { return }
                self.show(buf, capturedAt: capturedAt, due: when, kind: kind)
            }
            return
        }
        let t = DispatchSource.makeTimerSource(flags: .strict, queue: showQ)
        t.schedule(deadline: .now() + d, leeway: .nanoseconds(0))
        t.setEventHandler {
            t.cancel()
            if let ep = epoch, ep != self.currentEpoch() { return }
            if kind != "R", epoch != nil, hostNow() > when + 0.006 { return }
            self.show(buf, capturedAt: capturedAt, due: when, kind: kind)
        }
        t.resume()
    }

    private func show(_ buf: CVPixelBuffer, capturedAt: Double?, due: Double = 0, kind: String = "R",
                      gpuDone: DispatchSemaphore? = nil, pipelinedAfterGen: Bool = false) {
        let upMode = upscaler
        let hdr = hdrMode
        let tSubmit = hostNow()
        let res = display.present(buf, upscaler: upMode, hdr: hdr) { [weak self] gpuMs, finishedAt in
            gpuDone?.signal()
            guard let self else { return }
            self.lock.lock()
            if self.lastShown > 0 {
                let gap = (finishedAt - self.lastShown) * 1000.0
                if gap > 0 && gap < 250 { self.showGaps.append(gap) }
            }
            self.lastShown = finishedAt
            if pipelinedAfterGen {
                // Exclude queued wait behind optical flow so reported upscale ms reflects true upscale work.
                let pureMs = (finishedAt - max(tSubmit, self.lastGenDoneAt)) * 1000.0
                if pureMs > 0.05 && pureMs < 100 { self.upMs.append(pureMs) }
            } else if gpuMs > 0 {
                self.upMs.append(gpuMs)
            }
            if let c = capturedAt { self.delayMs.append((finishedAt - c) * 1000) }
            self.lock.unlock()
        }
        if !res.presented {
            gpuDone?.signal()
            // Window may be hidden/occluded during headless runs; still account for honest delay on real frames.
            lock.lock()
            nDropDraw += 1
            if let c = capturedAt { delayMs.append((tSubmit - c) * 1000) }
            if lastShown > 0 { showGaps.append((tSubmit - lastShown) * 1000) }
            lastShown = tSubmit
            lock.unlock()
        }
        let t = hostNow()
        lock.lock()
        nShown += 1
        if probe != nil { probeHanded += 1 }
        lock.unlock()
        record("S,%@,%.4f,%.4f,%.4f\n", kind, t, due, capturedAt ?? 0)
    }

    // MARK: Statistics

    private func record(_ format: String, _ args: CVarArg...) {
        guard frameLog != nil else { return }
        lock.lock(); defer { lock.unlock() }
        if logLines < 400_000 { logBuf += String(format: format, arguments: args); logLines += 1 }
    }

    struct Stats {
        var real = 0, generated = 0, shown = 0, longGaps = 0, late = 0
        var arrived = 0
        var brightness = 0.0
        var delayMs = 0.0, generateMs = 0.0, upscaleMs = 0.0, arriveMs = 0.0
        var mode: FrameGenMode = .predict2x
        var genOn = true
        var line = ""
    }

    func takeStats() -> Stats {
        lock.lock(); defer { lock.unlock() }
        func med(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.sorted()[v.count / 2] }
        func sd(_ v: [Double]) -> Double {
            guard v.count > 1 else { return 0 }
            let m = v.reduce(0, +) / Double(v.count)
            return (v.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(v.count)).squareRoot()
        }
        let m = mode, gOn = genOn, upMode = upscaler, hMode = hdrMode
        let edr = display.liveEDRHeadroom
        let hdrStr: String = {
            if hMode == .off { return "sdr" }
            if edr.potential > 1.01 { return String(format: "%@(%.1fx)", hMode.shortTag, edr.current) }
            return "\(hMode.shortTag)(sdr-disp)"
        }()
        let dispStr = upMs.isEmpty
            ? "\(upMode.shortTag) idle"
            : String(format: "%@ %.1f ms", upMode.shortTag, med(upMs))
        let pacingStr: String = {
            switch m {
            case .metalInterp2x, .metalInterp4x: return "metal-interp"
            case .predict2x, .predict4x: return "zero-hold"
            case .interpolate: return evenPacing ? "even" : "immediate"
            }
        }()
        let dropStr = nDropDraw > 0 ? "  dropDraw \(nDropDraw)" : ""
        let s = String(format: "%dx%d  [%@]  real %d  gen %d%@  shown %d fps  spacing +/-%.1f ms  gaps>25ms %d  late %d  arrive %.0f ms  gen %.1f ms  %@  %@  delay %.1f ms  %@  FG %@  %@%@",
                       width, height, gOn ? m.shortTag : "off", nReal, nGen, nFail > 0 ? " (FAILED \(nFail))" : "",
                       nShown, sd(showGaps), showGaps.filter { $0 > 25 }.count, nLateGen,
                       med(arriveMs), med(genMs), dispStr, hdrStr, med(delayMs), pacingStr, gOn ? "on" : "OFF", turbo ? "gpu-warm" : "eco", dropStr)
        if let h = frameLog, !logBuf.isEmpty, let d = logBuf.data(using: .utf8) { h.write(d) }
        logBuf = ""
        let out = Stats(real: nReal, generated: nGen, shown: nShown, longGaps: showGaps.filter { $0 > 25 }.count, late: nLateGen,
                        arrived: nArrived, brightness: brightness,
                        delayMs: med(delayMs), generateMs: med(genMs), upscaleMs: med(upMs), arriveMs: med(arriveMs),
                        mode: m, genOn: gOn, line: s)
        nReal = 0; nGen = 0; nShown = 0; nFail = 0; nLateGen = 0; nArrived = 0; nDropDraw = 0
        genMs.removeAll(); delayMs.removeAll(); showGaps.removeAll(); upMs.removeAll(); arriveMs.removeAll()
        return out
    }

    // MARK: On-screen measurement

    func startOutputProbe(window: SCWindow) async -> Bool {
        let p = OutputProbe(); p.engine = self
        clearProbe()
        guard (try? await p.start(window: window)) != nil else { return false }
        probe = p
        return true
    }
    func noteOutput(_ t: Double) {
        lock.lock(); probeTimes.append(t); lock.unlock()
        record("O,,%.4f,0,0\n", t)
    }
    private func clearProbe() { lock.lock(); probeTimes.removeAll(); probeHanded = 0; lock.unlock() }
    private func takeProbe() -> ([Double], Int) {
        lock.lock(); defer { lock.unlock() }
        let r = (probeTimes.sorted(), probeHanded); probeTimes.removeAll(); return r
    }
    func finishProbe() async -> (short: String, full: String) {
        await probe?.stop(); probe = nil
        let (ts, handed) = takeProbe()
        guard ts.count > 20, let first = ts.first, let last = ts.last, last - first > 2 else {
            return ("No measurement: the window was not visible", "on-screen measurement: no data (is the window visible?)")
        }
        let g = zip(ts, ts.dropFirst()).map { ($1 - $0) * 1000 }.sorted()
        let dur = last - first, m = g.reduce(0, +) / Double(g.count)
        let sd = (g.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(g.count)).squareRoot()
        func pc(_ p: Double) -> Double { g[min(g.count - 1, Int(Double(g.count) * p))] }
        let full = String(format: "ON SCREEN over %.0f s: %.1f updates/s (handed over %.1f/s)  spacing +/-%.1f ms  p5 %.1f  p50 %.1f  p95 %.1f  max %.0f  gaps>25ms %.1f/s",
                      dur, Double(ts.count - 1) / dur, Double(handed) / dur, sd, pc(0.05), pc(0.5), pc(0.95), g.last ?? 0, Double(g.filter { $0 > 25 }.count) / dur)
        return (String(format: "On screen: %.1f frames a second, spacing ±%.1f ms", Double(ts.count - 1) / dur, sd), full)
    }
}

struct EngineError: LocalizedError {
    let message: String
    init(_ m: String) { message = m }
    var errorDescription: String? { message }
}
