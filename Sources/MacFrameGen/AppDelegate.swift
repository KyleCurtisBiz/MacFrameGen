import AppKit
import AVFoundation
import QuartzCore
import ScreenCaptureKit

/// How the 16:9 console feed fits inside taller displays like the 16:10 MacBook Pro XDR screen (cycle with `Z`).
enum DisplayFillMode: String, CaseIterable {
    /// Exact 16:9 aspect ratio (zero distortion, full HUD, black bars top/bottom on 16:10 displays).
    case fit = "fit"
    /// Stretches 16:9 cleanly to fill 16:10 edge-to-edge (zero HUD cut off, ~11% taller).
    case stretch = "stretch"
    /// Zooms 16:9 to fill top-to-bottom with zero distortion (crops ~5% off left and right edges).
    case zoom = "zoom"

    var label: String {
        switch self {
        case .fit: return "Fit (16:9, No Distortion)"
        case .stretch: return "Stretch to Fill (16:10)"
        case .zoom: return "Zoom to Fill (Crop Sides)"
        }
    }

    var next: DisplayFillMode {
        switch self {
        case .fit: return .stretch
        case .stretch: return .zoom
        case .zoom: return .fit
        }
    }
}

/// The window, the menus and the glue between the capture card and the engine.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuItemValidation, NSMenuDelegate {
    private let options: Options
    private var window: NSWindow!
    private var display: MetalDisplay!
    private var engine: Engine!
    private var card: CardSource?
    private var activeDevice: AVCaptureDevice?
    private var starting = false

    private var hud: HUD!
    private let message = NSTextField(wrappingLabelWithString: "")
    private var measuring = false
    private var selfTestSeconds = 0
    private var silentSeconds = 0, blackSeconds = 0, warning: String?
    private var stressTimer: Timer?

    private var logHandle: FileHandle?
    private var statsTimer: Timer?, layoutTimer: Timer?
    private var link: CADisplayLink?
    private let sourceMenu = NSMenu(title: "Source")
    private let defaults = UserDefaults.standard
    private var fillMode: DisplayFillMode = .fit

    private enum Key {
        static let gen = "frameGeneration", mode = "frameGenMode", upscaler = "upscalerMode", hdr = "hdrMode", fill = "displayFillMode", tuneCard = "autoTuneMS213x"
        static let turbo = "turbo", even = "evenPacing", display = "showDisplay", detail = "detailedStats", device = "deviceID"
    }
    private static let noCard = "No capture card found.\n\nPlug in a USB HDMI capture card. It will start by itself."

    init(options: Options) { self.options = options }

    // MARK: Launch

    func applicationDidFinishLaunching(_ n: Notification) {
        openLog()
        guard let disp = MetalDisplay(), let pred = FramePredictor() else {
            fail("Could not initialize Metal graphics on this Mac.")
            return
        }
        display = disp
        buildWindow()
        buildMenus()

        defaults.register(defaults: [
            Key.gen: true,
            Key.mode: FrameGenMode.metalInterp2x.rawValue,
            Key.upscaler: UpscalerMode.neuralSharp.rawValue,
            Key.hdr: HDRMode.balanced.rawValue,
            Key.fill: DisplayFillMode.fit.rawValue,
            Key.tuneCard: true,
            Key.turbo: true,
            Key.even: true,
            Key.display: true,
            Key.detail: false,
        ])
        engine = Engine(display: display, predictor: pred)
        let isSelfTest = options.has("--selftest")
        engine.genOn = isSelfTest ? true : defaults.bool(forKey: Key.gen)
        if let mStr = options.value("--mode"), let m = FrameGenMode(rawValue: mStr) {
            engine.mode = m
        } else if let saved = defaults.string(forKey: Key.mode), let m = FrameGenMode(rawValue: saved) {
            engine.mode = m
        }
        if options.has("--no-upscale") {
            engine.upscaler = .off
        } else if let uStr = options.value("--upscaler"), let u = UpscalerMode(rawValue: uStr) {
            engine.upscaler = u
        } else if let saved = defaults.string(forKey: Key.upscaler), let u = UpscalerMode(rawValue: saved) {
            engine.upscaler = u
        } else {
            engine.upscaler = .neuralSharp
        }
        if let hStr = options.value("--hdr"), let h = HDRMode(rawValue: hStr) {
            engine.hdrMode = h
        } else if let saved = defaults.string(forKey: Key.hdr), let h = HDRMode(rawValue: saved) {
            engine.hdrMode = h
        } else {
            engine.hdrMode = .balanced
        }
        if let saved = defaults.string(forKey: Key.fill), let f = DisplayFillMode(rawValue: saved) {
            fillMode = f
        }
        engine.turbo = defaults.bool(forKey: Key.turbo) && !options.has("--no-turbo")
        engine.evenPacing = defaults.bool(forKey: Key.even) && options.value("--pacing") != "immediate"
        hud.visible = defaults.bool(forKey: Key.display); hud.detailed = defaults.bool(forKey: Key.detail)
        if let p = options.value("--frames") {
            FileManager.default.createFile(atPath: p, contents: nil)
            engine.frameLog = FileHandle(forWritingAtPath: p)
        }

        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in
            let key = e.charactersIgnoringModifiers?.lowercased() ?? "", mods = e.modifierFlags
            let used = MainActor.assumeIsolated { self?.handleKey(key, mods) ?? false }
            return used ? nil : e
        }
        statsTimer = Timer.scheduledTimer(timeInterval: 1, target: self, selector: #selector(statsTick), userInfo: nil, repeats: true)
        if isSelfTest {
            window.orderBack(nil)
            runSelfTest()
            return
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        layoutTimer = Timer.scheduledTimer(timeInterval: 0.5, target: self, selector: #selector(updateOutputSize), userInfo: nil, repeats: true)
        let nc = NotificationCenter.default
        nc.addObserver(self, selector: #selector(deviceConnected(_:)), name: AVCaptureDevice.wasConnectedNotification, object: nil)
        nc.addObserver(self, selector: #selector(deviceDisconnected(_:)), name: AVCaptureDevice.wasDisconnectedNotification, object: nil)
        nc.addObserver(self, selector: #selector(restartDevice), name: AVCaptureSession.runtimeErrorNotification, object: nil)
        nc.addObserver(self, selector: #selector(updateVisibility), name: NSWindow.didChangeOcclusionStateNotification, object: window)
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(restartDevice), name: NSWorkspace.didWakeNotification, object: nil)
        startPreferredDevice()
    }

    func applicationWillTerminate(_ n: Notification) { engine?.stop() }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }
    func windowDidResize(_ notification: Notification) { updateOutputSize() }
    func windowDidMiniaturize(_ notification: Notification) { updateVisibility() }
    func windowDidDeminiaturize(_ notification: Notification) { updateVisibility() }

    @objc private func updateVisibility() {
        guard !options.has("--selftest"), let w = window, engine != nil else { return }
        let vis = w.occlusionState.contains(.visible) && !w.isMiniaturized
        engine.windowVisible = vis
        link?.isPaused = !vis
    }

    private func openLog() {
        let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/MacFrameGen")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let p = options.value("--log") ?? dir.appendingPathComponent("macframegen.log").path
        FileManager.default.createFile(atPath: p, contents: nil)
        logHandle = FileHandle(forWritingAtPath: p)
    }

    private func log(_ s: String) {
        print(s)
        if let h = logHandle, let d = (s + "\n").data(using: .utf8) { h.write(d) }
    }

    private func buildWindow() {
        let w = NSWindow(contentRect: NSRect(x: 120, y: 120, width: 1280, height: 720),
                         styleMask: [.titled, .closable, .resizable, .miniaturizable], backing: .buffered, defer: false)
        w.title = "MacFrameGen"
        w.collectionBehavior = [.fullScreenPrimary]
        w.backgroundColor = .black
        w.contentAspectRatio = NSSize(width: 16, height: 9)
        w.isReleasedWhenClosed = false
        w.delegate = self

        let v = NSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720))
        v.wantsLayer = true; v.layer?.backgroundColor = NSColor.black.cgColor
        // Dedicated bottom-most container view for CAMetalLayer so HUD and status messages always stay strictly above video.
        let videoView = NSView(frame: v.bounds)
        videoView.wantsLayer = true
        videoView.layer?.backgroundColor = NSColor.black.cgColor
        videoView.layer?.masksToBounds = true
        videoView.autoresizingMask = [.width, .height]
        display.layer.frame = videoView.bounds
        display.layer.zPosition = -1
        videoView.layer?.addSublayer(display.layer)
        v.addSubview(videoView)

        message.font = .systemFont(ofSize: 18, weight: .medium)
        message.textColor = .white; message.alignment = .center
        message.frame = NSRect(x: 40, y: v.bounds.midY - 60, width: v.bounds.width - 80, height: 120)
        message.autoresizingMask = [.width, .minYMargin, .maxYMargin]
        message.isHidden = true
        v.addSubview(message)
        w.contentView = v
        window = w
        hud = HUD(in: v)

        // Request 120 Hz on ProMotion displays so presented frames scan out within ~8 ms (and 120 fps mode runs smooth).
        let dl = v.displayLink(target: self, selector: #selector(displayTick(_:)))
        dl.preferredFrameRateRange = CAFrameRateRange(minimum: 120, maximum: 120, preferred: 120)
        dl.add(to: .main, forMode: .common)
        link = dl
    }
    @objc private func displayTick(_ l: CADisplayLink) {}

    private func showMessage(_ s: String?) {
        message.stringValue = s ?? ""
        message.isHidden = s == nil
    }

    private func fail(_ msg: String) {
        log("FATAL: " + msg)
        let al = NSAlert(); al.messageText = "MacFrameGen"; al.informativeText = msg
        al.runModal()
        NSApp.terminate(nil)
    }

    // MARK: Capture device

    private func startPreferredDevice() {
        let all = CardSource.devices(includeBuiltIn: options.has("--include-built-in"))
        var pick: AVCaptureDevice?
        if let want = options.value("--device")?.lowercased() { pick = all.first { $0.localizedName.lowercased().contains(want) } }
        else if let saved = defaults.string(forKey: Key.device) { pick = all.first { $0.uniqueID == saved } }
        if let d = pick ?? all.first { start(d) } else { showMessage(AppDelegate.noCard) }
    }

    private func start(_ device: AVCaptureDevice) {
        guard !starting else { return }
        starting = true
        warning = nil; silentSeconds = 0; blackSeconds = 0
        showMessage("Starting \(device.localizedName)...")
        Task {
            defer { starting = false }
            guard await AVCaptureDevice.requestAccess(for: .video) else {
                fail("Camera permission is needed to read the capture card.\n\nOpen System Settings > Privacy & Security > Camera, switch on MacFrameGen, then start it again.")
                return
            }
            _ = await AVCaptureDevice.requestAccess(for: .audio)
            let c = CardSource()
            c.autoTuneMS213x = defaults.bool(forKey: Key.tuneCard)
            c.onTunerLog = { [weak me = self] msg in
                DispatchQueue.main.async { me?.log(msg) }
            }
            do { try engine.start(card: c, device: device) } catch {
                activeDevice = nil; card = nil
                showMessage("Could not start \(device.localizedName):\n\(error.localizedDescription)")
                log("could not start \(device.localizedName): \(error.localizedDescription)")
                return
            }
            card = c; activeDevice = device
            log("capture device: " + c.summary)
            log("modes offered: " + CardSource.formats(of: device).map { $0.description }.joined(separator: " | "))
            log("processing at \(engine.width)x\(engine.height) [mode \(engine.mode.shortTag)]")
            if c.summary.contains("COMPRESSED") { log("warning: this device only offers compressed video at its best mode; expect extra delay") }
            window.contentAspectRatio = NSSize(width: engine.width, height: engine.height)
            showMessage(nil)
            hud.live = true
            updateOutputSize()
        }
    }

    @objc private func selectDevice(_ item: NSMenuItem) {
        guard let d = item.representedObject as? AVCaptureDevice, d != activeDevice else { return }
        defaults.set(d.uniqueID, forKey: Key.device)
        start(d)
    }
    @objc private func restartDevice() {
        guard let d = activeDevice else { return }
        log("restarting \(d.localizedName)")
        start(d)
    }
    @objc private func deviceConnected(_ n: Notification) { if activeDevice == nil { startPreferredDevice() } }
    @objc private func deviceDisconnected(_ n: Notification) {
        guard let d = n.object as? AVCaptureDevice, d == activeDevice else { return }
        engine.stop(); activeDevice = nil; card = nil; hud.live = false
        warning = nil; silentSeconds = 0; blackSeconds = 0
        log("capture device disconnected")
        showMessage(AppDelegate.noCard)
    }

    // MARK: Timers

    @objc private func statsTick() {
        guard activeDevice != nil || options.has("--selftest") else { return }
        let s = engine.takeStats()
        hud.update(s)
        log(s.line)
        checkSignal(s)
        if options.has("--selftest") { selfTestSeconds += 1; if selfTestSeconds >= Int(options.value("--selftest-seconds") ?? "") ?? 6 { NSApp.terminate(nil) } }
    }

    private func checkSignal(_ s: Engine.Stats) {
        guard let d = activeDevice, !starting, engine.windowVisible else { silentSeconds = 0; blackSeconds = 0; return }
        silentSeconds = s.arrived == 0 ? silentSeconds + 1 : 0
        blackSeconds = (s.arrived > 0 && s.brightness < 20) ? blackSeconds + 1 : 0
        var w: String?
        if silentSeconds >= 3 {
            w = "No picture from \(d.localizedName).\n\nCheck the HDMI cable and that the console is switched on."
        } else if blackSeconds >= 12 {
            w = "The picture is black.\n\nIf it stays black, the console may be sending copy-protected video. On a PlayStation, turn HDCP off in Settings > System > HDMI."
        }
        if w != warning {
            warning = w
            showMessage(w)
            if let w { log("warning: " + w.replacingOccurrences(of: "\n", with: " ")) }
        }
    }

    /// Fits, stretches, or zooms CAMetalLayer inside the window and updates its exact real pixel size + XDR EDR headroom.
    @objc private func updateOutputSize() {
        guard let v = window?.contentView, engine != nil else { return }
        let aspect: CGFloat = engine.height > 0 ? CGFloat(engine.width) / CGFloat(engine.height) : (16.0 / 9.0)
        let bounds = v.bounds
        guard bounds.width > 0, bounds.height > 0 else { return }
        let boxW: CGFloat
        let boxH: CGFloat
        let gravity: CALayerContentsGravity
        switch fillMode {
        case .fit:
            boxW = min(bounds.width, bounds.height * aspect)
            boxH = boxW / aspect
            gravity = .resizeAspect
        case .stretch:
            boxW = bounds.width
            boxH = bounds.height
            gravity = .resize
        case .zoom:
            boxW = max(bounds.width, bounds.height * aspect)
            boxH = boxW / aspect
            gravity = .resizeAspect
        }
        let rect = CGRect(x: (bounds.width - boxW) * 0.5, y: (bounds.height - boxH) * 0.5, width: boxW, height: boxH)
        let sc = window.screen?.backingScaleFactor ?? 2
        if let scr = window.screen {
            display.setDisplayEDR(current: scr.maximumExtendedDynamicRangeColorComponentValue,
                                  potential: scr.maximumPotentialExtendedDynamicRangeColorComponentValue,
                                  enabled: engine.hdrMode != .off)
        }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        display.layer.contentsScale = sc
        display.layer.contentsGravity = gravity
        display.layer.frame = rect
        CATransaction.commit()
        engine.setOutputPixels(Int((boxW * sc).rounded()), Int((boxH * sc).rounded()))
    }

    private func runSelfTest() {
        let fps = Double(options.value("--selftest-fps") ?? "") ?? 30
        let size = (options.value("--selftest-size") ?? "1920x1080").split(separator: "x").compactMap { Int($0) }
        let (w, h) = size.count == 2 ? (size[0], size[1]) : (1920, 1080)
        do { try engine.startSelfTest(file: options.value("--selftest-file"), fps: fps, width: w, height: h) } catch { fail("self-test: \(error.localizedDescription)"); return }
        updateOutputSize()
        engine.setOutputPixels(3024, 1702)      // a 14-inch MacBook Pro's full-screen 16:9 box
        hud.live = true
        log("self-test: \(Int(fps)) fps in a 60 Hz stream at \(engine.width)x\(engine.height) [mode \(engine.mode.shortTag)], upscaling to 3024x1702")
        if options.has("--selftest-stress") {
            stressTimer = Timer.scheduledTimer(timeInterval: 0.5, target: self, selector: #selector(stressTick), userInfo: nil, repeats: true)
        }
    }

    @objc private func stressTick() {
        let fps = Double(options.value("--selftest-fps") ?? "") ?? 30
        do { try engine.startSelfTest(fps: fps, width: engine.width, height: engine.height) } catch { log("stress: restart failed: \(error.localizedDescription)") }
    }

    // MARK: Controls

    private func handleKey(_ key: String, _ mods: NSEvent.ModifierFlags) -> Bool {
        guard mods.intersection([.command, .control, .option]).isEmpty else { return false }
        switch key {
        case "g": toggleGen()
        case "m": cycleMode()
        case "u": cycleUpscaler()
        case "h": cycleHDR()
        case "z": cycleFillMode()
        case "a": toggleSound()
        case "s": toggleDisplay()
        case "f": window.toggleFullScreen(nil)
        default: return false
        }
        return true
    }

    private func setMode(_ m: FrameGenMode) {
        engine.mode = m
        defaults.set(m.rawValue, forKey: Key.mode)
        log("mode: \(m.label)")
        hud.say(m.label)
    }

    @objc private func cycleMode() { setMode(engine.mode.next) }
    @objc private func selectMetalInterp2x() { setMode(.metalInterp2x) }
    @objc private func selectMetalInterp4x() { setMode(.metalInterp4x) }
    @objc private func selectPredict2x() { setMode(.predict2x) }
    @objc private func selectPredict4x() { setMode(.predict4x) }
    @objc private func selectInterpolate() { setMode(.interpolate) }

    private func setUpscaler(_ u: UpscalerMode) {
        engine.upscaler = u
        defaults.set(u.rawValue, forKey: Key.upscaler)
        log("upscaler: \(u.label)")
        hud.say("Upscaler: \(u.label)")
    }

    @objc private func cycleUpscaler() { setUpscaler(engine.upscaler.next) }
    @objc private func selectUpNeuralSharp() { setUpscaler(.neuralSharp) }
    @objc private func selectUpNeural() { setUpscaler(.neural) }
    @objc private func selectUpMetalFXSharp() { setUpscaler(.metalFXSharp) }
    @objc private func selectUpMetalFX() { setUpscaler(.metalFX) }
    @objc private func selectUpOff() { setUpscaler(.off) }

    private func setHDR(_ h: HDRMode) {
        engine.hdrMode = h
        defaults.set(h.rawValue, forKey: Key.hdr)
        if let scr = window.screen {
            display.setDisplayEDR(current: scr.maximumExtendedDynamicRangeColorComponentValue,
                                  potential: scr.maximumPotentialExtendedDynamicRangeColorComponentValue,
                                  enabled: h != .off)
        }
        log("hdr: \(h.label)")
        hud.say("HDR Boost: \(h.label)")
    }

    @objc private func cycleHDR() { setHDR(engine.hdrMode.next) }
    @objc private func selectHDRBalanced() { setHDR(.balanced) }
    @objc private func selectHDRVivid() { setHDR(.vivid) }
    @objc private func selectHDROff() { setHDR(.off) }

    private func setFillMode(_ f: DisplayFillMode) {
        fillMode = f
        defaults.set(f.rawValue, forKey: Key.fill)
        updateOutputSize()
        log("screen fit: \(f.label)")
        hud.say("Screen: \(f.label)")
    }

    @objc private func cycleFillMode() { setFillMode(fillMode.next) }
    @objc private func selectFillFit() { setFillMode(.fit) }
    @objc private func selectFillStretch() { setFillMode(.stretch) }
    @objc private func selectFillZoom() { setFillMode(.zoom) }

    @objc private func toggleGen() { engine.genOn.toggle(); defaults.set(engine.genOn, forKey: Key.gen); hud.say("Frame generation \(engine.genOn ? "on" : "off")") }
    @objc private func toggleTurbo() { engine.turbo.toggle(); defaults.set(engine.turbo, forKey: Key.turbo); hud.say("Fast GPU mode \(engine.turbo ? "on" : "off")") }
    @objc private func toggleTuneCard() {
        let next = !defaults.bool(forKey: Key.tuneCard)
        defaults.set(next, forKey: Key.tuneCard)
        card?.autoTuneMS213x = next
        hud.say("MS213x low-latency tune \(next ? "on" : "off") (applies on reconnect)")
    }
    @objc private func togglePacing() { engine.evenPacing.toggle(); defaults.set(engine.evenPacing, forKey: Key.even); hud.say("Even frame pacing \(engine.evenPacing ? "on" : "off")") }
    @objc private func toggleDisplay() {
        hud.visible.toggle(); defaults.set(hud.visible, forKey: Key.display)
        if !hud.visible { hud.say("Display hidden (S to show)") }
    }
    @objc private func toggleDetail() { hud.detailed.toggle(); defaults.set(hud.detailed, forKey: Key.detail) }
    @objc private func toggleSound() {
        guard let a = card?.audioOut else { return }
        a.volume = a.volume > 0 ? 0 : 1
        log("sound \(a.volume > 0 ? "on" : "off")")
        hud.say("Sound \(a.volume > 0 ? "on" : "off")")
    }

    @objc private func measure() {
        guard !measuring, window.isVisible else { return }
        measuring = true
        hud.say("Measuring what reaches the screen...", seconds: 10)
        Task {
            guard await startProbe() else {
                finishMeasure("Needs Screen Recording permission (System Settings > Privacy & Security)", "on-screen measurement: no Screen Recording permission")
                return
            }
            try? await Task.sleep(nanoseconds: 10_000_000_000)
            let r = await engine.finishProbe()
            finishMeasure(r.short, r.full)
        }
    }
    private func finishMeasure(_ short: String, _ full: String) {
        log(full); hud.say(short, seconds: 8); measuring = false
    }
    private func startProbe() async -> Bool {
        let num = CGWindowID(window.windowNumber)
        for _ in 0..<10 {
            if let c = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true),
               let w = c.windows.first(where: { $0.windowID == num }) {
                return await engine.startOutputProbe(window: w)
            }
            try? await Task.sleep(nanoseconds: 300_000_000)
        }
        return false
    }

    // MARK: Menus

    private func buildMenus() {
        let main = NSMenu()
        func add(_ m: NSMenu) { let i = NSMenuItem(); i.submenu = m; main.addItem(i) }
        func item(_ m: NSMenu, _ title: String, _ action: Selector, _ key: String, bare: Bool = true, target: AnyObject? = nil) {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            if bare { i.keyEquivalentModifierMask = [] }
            i.target = target
            m.addItem(i)
        }
        let appMenu = NSMenu()
        item(appMenu, "About MacFrameGen", #selector(NSApplication.orderFrontStandardAboutPanel(_:)), "", bare: false)
        appMenu.addItem(.separator())
        item(appMenu, "Hide MacFrameGen", #selector(NSApplication.hide(_:)), "h", bare: false)
        item(appMenu, "Quit MacFrameGen", #selector(NSApplication.terminate(_:)), "q", bare: false)
        add(appMenu)

        let c = NSMenu(title: "Controls")
        item(c, "Frame Generation", #selector(toggleGen), "g", target: self)
        c.addItem(.separator())
        item(c, "Smooth 60 fps (Metal Interp)", #selector(selectMetalInterp2x), "", bare: false, target: self)
        item(c, "Smooth 120 fps (Metal Interp)", #selector(selectMetalInterp4x), "", bare: false, target: self)
        item(c, "Predict 60 fps (Zero Lag)", #selector(selectPredict2x), "", bare: false, target: self)
        item(c, "Predict 120 fps (Zero Lag)", #selector(selectPredict4x), "", bare: false, target: self)
        item(c, "Interpolate 60 fps (Apple)", #selector(selectInterpolate), "", bare: false, target: self)
        item(c, "Cycle Mode", #selector(cycleMode), "m", target: self)
        c.addItem(.separator())
        item(c, "Neural 4K + Sharp (ArtCNN + RCAS)", #selector(selectUpNeuralSharp), "", bare: false, target: self)
        item(c, "Neural 4K Natural (ArtCNN)", #selector(selectUpNeural), "", bare: false, target: self)
        item(c, "MetalFX + Sharp (Fast)", #selector(selectUpMetalFXSharp), "", bare: false, target: self)
        item(c, "Apple MetalFX (Classic)", #selector(selectUpMetalFX), "", bare: false, target: self)
        item(c, "Upscaler Off (Catmull-Rom)", #selector(selectUpOff), "", bare: false, target: self)
        item(c, "Cycle Upscaler", #selector(cycleUpscaler), "u", target: self)
        c.addItem(.separator())
        item(c, "XDR HDR + Filmic (Balanced)", #selector(selectHDRBalanced), "", bare: false, target: self)
        item(c, "XDR HDR + Filmic (Vivid)", #selector(selectHDRVivid), "", bare: false, target: self)
        item(c, "HDR Boost Off (Standard SDR)", #selector(selectHDROff), "", bare: false, target: self)
        item(c, "Cycle HDR Boost", #selector(cycleHDR), "h", target: self)
        c.addItem(.separator())
        item(c, "Screen: Fit (16:9)", #selector(selectFillFit), "", bare: false, target: self)
        item(c, "Screen: Stretch to Fill (16:10)", #selector(selectFillStretch), "", bare: false, target: self)
        item(c, "Screen: Zoom to Fill (Crop Sides)", #selector(selectFillZoom), "", bare: false, target: self)
        item(c, "Cycle Screen Fit", #selector(cycleFillMode), "z", target: self)
        c.addItem(.separator())
        item(c, "Sound", #selector(toggleSound), "a", target: self)
        c.addItem(.separator())
        item(c, "Show Frame Rate", #selector(toggleDisplay), "s", target: self)
        add(c)

        let adv = NSMenu(title: "Advanced")
        item(adv, "Tune MS213x Card for Low Latency", #selector(toggleTuneCard), "", bare: false, target: self)
        item(adv, "Fast GPU Mode (keeps GPU awake)", #selector(toggleTurbo), "", bare: false, target: self)
        item(adv, "Even Frame Pacing (Interpolation mode)", #selector(togglePacing), "", bare: false, target: self)
        adv.addItem(.separator())
        item(adv, "Show Detailed Numbers", #selector(toggleDetail), "", bare: false, target: self)
        item(adv, "Measure What Reaches the Screen (10 s)", #selector(measure), "", bare: false, target: self)
        add(adv)

        sourceMenu.delegate = self
        add(sourceMenu)

        let w = NSMenu(title: "Window")
        item(w, "Minimize", #selector(NSWindow.performMiniaturize(_:)), "m", bare: false)
        item(w, "Toggle Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f")
        add(w)
        NSApp.mainMenu = main
        NSApp.windowsMenu = w
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        guard menu === sourceMenu else { return }
        menu.removeAllItems()
        let all = CardSource.devices(includeBuiltIn: options.has("--include-built-in"))
        if all.isEmpty {
            let i = NSMenuItem(title: "No capture card found", action: nil, keyEquivalent: ""); i.isEnabled = false
            menu.addItem(i)
        }
        for d in all {
            let i = NSMenuItem(title: d.localizedName, action: #selector(selectDevice(_:)), keyEquivalent: "")
            i.target = self; i.representedObject = d; i.state = d == activeDevice ? .on : .off
            menu.addItem(i)
        }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(toggleGen): item.state = engine.genOn ? .on : .off
        case #selector(selectMetalInterp2x): item.state = engine.mode == .metalInterp2x ? .on : .off
        case #selector(selectMetalInterp4x): item.state = engine.mode == .metalInterp4x ? .on : .off
        case #selector(selectPredict2x): item.state = engine.mode == .predict2x ? .on : .off
        case #selector(selectPredict4x): item.state = engine.mode == .predict4x ? .on : .off
        case #selector(selectInterpolate): item.state = engine.mode == .interpolate ? .on : .off
        case #selector(selectUpNeuralSharp): item.state = engine.upscaler == .neuralSharp ? .on : .off
        case #selector(selectUpNeural): item.state = engine.upscaler == .neural ? .on : .off
        case #selector(selectUpMetalFXSharp): item.state = engine.upscaler == .metalFXSharp ? .on : .off
        case #selector(selectUpMetalFX): item.state = engine.upscaler == .metalFX ? .on : .off
        case #selector(selectUpOff): item.state = engine.upscaler == .off ? .on : .off
        case #selector(selectHDRBalanced): item.state = engine.hdrMode == .balanced ? .on : .off
        case #selector(selectHDRVivid): item.state = engine.hdrMode == .vivid ? .on : .off
        case #selector(selectHDROff): item.state = engine.hdrMode == .off ? .on : .off
        case #selector(selectFillFit): item.state = fillMode == .fit ? .on : .off
        case #selector(selectFillStretch): item.state = fillMode == .stretch ? .on : .off
        case #selector(selectFillZoom): item.state = fillMode == .zoom ? .on : .off
        case #selector(toggleTuneCard): item.state = defaults.bool(forKey: Key.tuneCard) ? .on : .off
        case #selector(toggleTurbo): item.state = engine.turbo ? .on : .off
        case #selector(togglePacing): item.state = engine.evenPacing ? .on : .off
        case #selector(toggleDisplay): item.state = hud.visible ? .on : .off
        case #selector(toggleDetail): item.state = hud.detailed ? .on : .off
        case #selector(toggleSound):
            item.state = (card?.audioOut?.volume ?? 0) > 0 ? .on : .off
            return card?.audioOut != nil
        case #selector(measure): return !measuring
        default: break
        }
        return true
    }
}
