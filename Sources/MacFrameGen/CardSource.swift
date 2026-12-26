import AVFoundation
import CoreMedia
import CoreVideo

/// A USB capture card (any UVC video device) as the frame source, plus its sound in an independent audio session.
///
/// Keeping audio in its own `AVCaptureSession` uncouples the video capture clock from the USB audio clock so
/// CoreMedia does not buffer video frames to stay synced with audio drift.
final class CardSource: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    struct Format {
        let format: AVCaptureDevice.Format
        let fps: Double
        let width: Int, height: Int
        let subtype: String
        let compressed: Bool
        var description: String { "\(width)x\(height) up to \(Int(fps.rounded())) fps \(subtype)\(compressed ? " (compressed)" : "")" }
    }

    let session = AVCaptureSession()
    let audioSession = AVCaptureSession()
    private weak var engine: Engine?
    private(set) var audioOut: AVCaptureAudioPreviewOutput?
    private(set) var summary = ""
    private let tuner = MS213xTuner()
    private let stateLock = NSLock()
    private var _didTune = false
    private var _autoTuneMS213x = true
    private var _onTunerLog: ((String) -> Void)?
    var autoTuneMS213x: Bool {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _autoTuneMS213x }
        set { stateLock.lock(); _autoTuneMS213x = newValue; stateLock.unlock() }
    }
    var onTunerLog: ((String) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onTunerLog }
        set { stateLock.lock(); _onTunerLog = newValue; stateLock.unlock() }
    }

    // MARK: Finding devices

    /// External video devices, capture cards first. An iPhone nearby also shows up as an external camera
    /// (Continuity Camera), so those are left out.
    static func devices(includeBuiltIn: Bool = false) -> [AVCaptureDevice] {
        var types: [AVCaptureDevice.DeviceType] = [.external]
        if includeBuiltIn { types.append(.builtInWideAngleCamera) }
        let all = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video, position: .unspecified).devices
            .filter { !$0.modelID.hasPrefix("iPhone") && !$0.modelID.hasPrefix("iPad") }
        return all.filter { $0.modelID.contains("UVC") } + all.filter { !$0.modelID.contains("UVC") }
    }

    private static func fourcc(_ t: FourCharCode) -> String {
        String(bytes: [UInt8(t >> 24), UInt8((t >> 16) & 255), UInt8((t >> 8) & 255), UInt8(t & 255)], encoding: .ascii) ?? "\(t)"
    }
    private static let compressedTypes: Set<String> = ["jpeg", "dmb1", "avc1", "hvc1", "mjpg", "MJPG"]

    static func formats(of device: AVCaptureDevice) -> [Format] {
        device.formats.map { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            let sub = fourcc(CMFormatDescriptionGetMediaSubType(f.formatDescription))
            return Format(format: f, fps: f.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 0,
                          width: Int(d.width), height: Int(d.height), subtype: sub, compressed: compressedTypes.contains(sub))
        }
    }

    /// Picks the card's mode: 60+ fps first, then uncompressed (compressed modes add delay and lose quality),
    /// then 1080p, then native `yuvs` (4:2:2 YUY2 over USB -> GPU-converted to NV12 in 0.07 ms, skipping macOS CPU conversion).
    static func bestFormat(for device: AVCaptureDevice) -> Format? {
        func score(_ f: Format) -> Int {
            var s = (f.fps >= 59 ? 1000 : Int(f.fps)) + (f.compressed ? 0 : 100)
            s += f.height == 1080 ? 50 : (f.height == 720 ? 30 : 0)
            if f.height > 1080 { s -= 40 }
            if f.subtype == "yuvs" { s += 20 }
            else if f.subtype == "420v" { s += 10 }
            return s
        }
        var best: Format?
        for f in formats(of: device) where best == nil || score(f) > score(best!) { best = f }
        return best
    }

    // MARK: Running

    func start(device: AVCaptureDevice, format f: Format, width: Int, height: Int, queue: DispatchQueue, engine: Engine) throws {
        stop()
        self.engine = engine
        stateLock.lock(); _didTune = false; stateLock.unlock()

        session.beginConfiguration()
        for i in session.inputs { session.removeInput(i) }
        for o in session.outputs { session.removeOutput(o) }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { session.commitConfiguration(); throw EngineError("cannot open \(device.localizedName)") }
        session.addInput(input)

        try device.lockForConfiguration()
        device.activeFormat = f.format
        let use = min(f.fps, 120)
        if let r = f.format.videoSupportedFrameRateRanges.first(where: { $0.maxFrameRate >= use - 0.5 }) {
            let dur = use >= r.maxFrameRate - 0.5 ? r.minFrameDuration : CMTime(value: 1, timescale: CMTimeScale(use))
            device.activeVideoMinFrameDuration = dur; device.activeVideoMaxFrameDuration = dur
        }
        device.unlockForConfiguration()
        summary = "\(device.localizedName): \(f.width)x\(f.height) at \(Int(f.fps.rounded())) fps, \(f.subtype) \(f.compressed ? "(COMPRESSED mode)" : "(uncompressed)")"

        let out = AVCaptureVideoDataOutput()
        // Keep the card's native pixel format when uncompressed 4:2:0 or 4:2:2 (YUY2/UYVY) matches our size,
        // avoiding macOS CoreMedia software pixel-format conversion (FramePredictor converts YUY2 on GPU in 0.07 ms).
        let nativeSize = (width == f.width && height == f.height)
        let pixFmt: OSType = {
            if nativeSize && f.subtype == "yuvs" { return kCVPixelFormatType_422YpCbCr8_yuvs }
            if nativeSize && f.subtype == "2vuy" { return kCVPixelFormatType_422YpCbCr8 }
            return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        }()
        out.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: pixFmt,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ]
        out.alwaysDiscardsLateVideoFrames = true
        out.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(out) else { session.commitConfiguration(); throw EngineError("cannot read video from \(device.localizedName)") }
        session.addOutput(out)
        session.commitConfiguration()
        session.startRunning()

        // Sound runs in its own session so USB audio clock drift never buffers or stalls video frames.
        audioOut = nil
        audioSession.beginConfiguration()
        for i in audioSession.inputs { audioSession.removeInput(i) }
        for o in audioSession.outputs { audioSession.removeOutput(o) }
        let vid = device.uniqueID.lowercased()
        let usb = vid.count >= 8 ? String(vid.suffix(8)) : ""
        let audioDev = device.linkedDevices.first { $0.hasMediaType(.audio) }
            ?? AVCaptureDevice.DiscoverySession(deviceTypes: [.external, .microphone], mediaType: .audio, position: .unspecified).devices
                .filter { !$0.modelID.hasPrefix("iPhone") && !$0.uniqueID.contains("BuiltIn") }
                .first { a in
                    a.uniqueID.contains(device.localizedName) || a.localizedName.contains(device.localizedName)
                        || (usb.count == 8 && a.modelID.lowercased().replacingOccurrences(of: ":", with: "").contains(usb))
                }
        if let a = audioDev, let ai = try? AVCaptureDeviceInput(device: a), audioSession.canAddInput(ai) {
            audioSession.addInput(ai)
            let ap = AVCaptureAudioPreviewOutput(); ap.volume = 1
            if audioSession.canAddOutput(ap) {
                audioSession.addOutput(ap)
                audioOut = ap
                summary += "; sound from \(a.localizedName) (separate clock)"
            }
        } else { summary += "; no sound device found for it" }
        audioSession.commitConfiguration()
        if audioOut != nil { audioSession.startRunning() }
    }

    func stop() {
        stateLock.lock()
        let shouldRestore = _didTune
        _didTune = false
        stateLock.unlock()
        if shouldRestore { tuner.restoreSync() }
        if session.isRunning { session.stopRunning() }
        if audioSession.isRunning { audioSession.stopRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
        var shouldTune = false
        var logCb: ((String) -> Void)?
        stateLock.lock()
        if _autoTuneMS213x && !_didTune {
            _didTune = true
            shouldTune = true
            logCb = _onTunerLog
        }
        stateLock.unlock()
        if shouldTune {
            tuner.tuneAsync { msg in logCb?(msg) }
        }
        var t = CMSampleBufferGetPresentationTimeStamp(sb)
        if let clk = session.synchronizationClock { t = CMSyncConvertTime(t, from: clk, to: CMClockGetHostTimeClock()) }
        engine?.submit(pb, t.seconds)
    }
}
