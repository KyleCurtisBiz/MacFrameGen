import Foundation
import IOKit.hid

/// Live low-latency USB HID hardware tuner for MacroSilicon MS2130 / MS2131 / MS2130S capture cards (`345F:213x`).
///
/// Uses macOS's native `IOKit.hid` framework (no libusb or root required) on the card's vendor HID interface
/// (Usage Page `0xFF00`) right after streaming starts:
///   - On `open-ms2130` firmware: selects single-buffer genlocked low-latency mode (`0xA2 key=1 val=1`, 16.6 ms at
///     1080p60) while MacFrameGen runs and restores the previous mode when stopped.
///   - On stock MS2130 / MS2131 firmware: forces single-buffer SDRAM (`0xF596=0x00, 0xF589=0x0F`, saving ~17 ms
///     with zero flashing), trims unused blanking, and disables artificial sharpening / contrast range-lift.
final class MS213xTuner {
    private let lock = NSLock()
    private var openFwPrevMode: Int?
    private var tunedStock = false
    private var lastPid: Int = 0
    private let q = DispatchQueue(label: "macframegen.ms213x", qos: .utility)

    /// Tunes a connected MS213x capture card asynchronously. Call once the first video frame arrives
    /// (after UVC STREAMON has finished initializing the card's registers).
    func tuneAsync(onStatus: @escaping (String) -> Void) {
        q.async { [weak self] in
            guard let self else { return }
            if let msg = self.tuneSync() { onStatus(msg) }
        }
    }

    /// Restores double-buffer / tear-free mode when streaming stops so other apps (OBS, recording) see defaults.
    func restoreSync() {
        lock.lock()
        let prev = openFwPrevMode
        let wasStock = tunedStock
        openFwPrevMode = nil
        tunedStock = false
        lock.unlock()
        guard prev != nil || wasStock else { return }
        _ = withDevice { dev, isOpen, isS, maxLen in
            if let prev, isOpen {
                _ = self.openFwConfig(dev, isS: isS, maxLen: maxLen, key: 1, set: true, val: UInt8(prev))
            } else if wasStock, !isOpen {
                // Safe double-buffer restore order (end first, then start)
                _ = self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF589, val: 0x1F)
                _ = self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF596, val: 0x10)
            }
            return nil
        }
    }

    private func tuneSync() -> String? {
        return withDevice { dev, isOpen, isS, maxLen in
            if isOpen {
                let prev = self.openFwConfig(dev, isS: isS, maxLen: maxLen, key: 1, set: false, val: 0)
                let now = self.openFwConfig(dev, isS: isS, maxLen: maxLen, key: 1, set: true, val: 1)
                if now == 1 {
                    self.lock.lock(); self.openFwPrevMode = prev >= 0 ? prev : nil; self.lock.unlock()
                    return "MS213x tuner: open-ms2130 detected -> enabled genlocked low-latency mode (~16.6 ms)"
                }
                return "MS213x tuner: open-ms2130 detected (could not toggle FRC mode via HID)"
            }

            // Stock MS2130 / MS2131 / MS2130S runtime tuning (identical register sequence to llmon)
            // 1. Force single-buffer SDRAM (saves ~1 full frame / ~17 ms at 60 Hz)
            guard self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF596, val: 0x00),
                  self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF589, val: 0x0F)
            else {
                return "MS213x tuner: found stock card but HID register write failed"
            }

            // 2. Trim unused front porch while preserving full back porch
            var timingNote = ""
            if let hdeEnd = self.readU16LE(dev, isS: isS, maxLen: maxLen, addr: 0xF630),
               let vdeEnd = self.readU16LE(dev, isS: isS, maxLen: maxLen, addr: 0xF634),
               let curHtot = self.readU16LE(dev, isS: isS, maxLen: maxLen, addr: 0xF622),
               let curVtot = self.readU16LE(dev, isS: isS, maxLen: maxLen, addr: 0xF624),
               hdeEnd >= 640, hdeEnd <= 4096, vdeEnd >= 480, vdeEnd <= 2160 {
                let newHtot = hdeEnd &+ 16
                let newVtot = vdeEnd &+ 4
                if newHtot < curHtot, newVtot < curVtot {
                    _ = self.writeU16LE(dev, isS: isS, maxLen: maxLen, addr: 0xF622, val: newHtot)
                    _ = self.writeU16LE(dev, isS: isS, maxLen: maxLen, addr: 0xF624, val: newVtot)
                    _ = self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF620, val: 0x01)
                    timingNote = ", trimmed blanking \(newHtot)x\(newVtot)"
                }
            }

            // 3. Disable artificial sharpening & luma/chroma range-lift
            _ = self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF6B0, val: 0x00)
            _ = self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF6BE, val: 0x11)
            _ = self.writeReg(dev, isS: isS, maxLen: maxLen, addr: 0xF6BF, val: 0x11)

            self.lock.lock(); self.tunedStock = true; self.lock.unlock()
            return "MS213x tuner: stock card tuned for low latency (single-buffer SDRAM -17 ms, bypassed post-proc\(timingNote))"
        }
    }

    // MARK: IOKit HID transport

    private func withDevice(_ body: (IOHIDDevice, Bool, Bool, Int) -> String?) -> String? {
        let mgr = IOHIDManagerCreate(kCFAllocatorDefault, IOOptionBits(kIOHIDOptionsTypeNone))
        let match: [String: Any] = [kIOHIDVendorIDKey as String: 0x345F]
        IOHIDManagerSetDeviceMatching(mgr, match as CFDictionary)
        guard IOHIDManagerOpen(mgr, IOOptionBits(kIOHIDOptionsTypeNone)) == kIOReturnSuccess else { return nil }
        defer { IOHIDManagerClose(mgr, IOOptionBits(kIOHIDOptionsTypeNone)) }

        guard let cfSet = IOHIDManagerCopyDevices(mgr), let devices = cfSet as? Set<IOHIDDevice> else { return nil }
        for dev in devices {
            let pid = (IOHIDDeviceGetProperty(dev, kIOHIDProductIDKey as CFString) as? NSNumber)?.intValue ?? 0
            guard pid == 0x2130 || pid == 0x2131 || pid == 0x2132 || pid == 0x2133 else { continue }
            let isS = (pid == 0x2132 || pid == 0x2133)
            let mfg = (IOHIDDeviceGetProperty(dev, kIOHIDManufacturerKey as CFString) as? String) ?? ""
            let prod = (IOHIDDeviceGetProperty(dev, kIOHIDProductKey as CFString) as? String) ?? ""
            let isOpen = mfg.hasPrefix("open-ms2130") || prod.hasPrefix("open-ms2130")
            let maxLen = (IOHIDDeviceGetProperty(dev, kIOHIDMaxFeatureReportSizeKey as CFString) as? NSNumber)?.intValue ?? 8

            guard IOHIDDeviceOpen(dev, IOOptionBits(kIOHIDOptionsTypeNone)) == kIOReturnSuccess else { continue }
            defer { IOHIDDeviceClose(dev, IOOptionBits(kIOHIDOptionsTypeNone)) }
            lock.lock(); lastPid = pid; lock.unlock()
            return body(dev, isOpen, isS, maxLen)
        }
        return nil
    }

    private func hidSet(_ dev: IOHIDDevice, isS: Bool, maxLen: Int, cmd: [UInt8]) -> Bool {
        var padded = [UInt8](repeating: 0, count: 8)
        for i in 0..<min(8, cmd.count) { padded[i] = cmd[i] }

        // Report ID 1: macOS IOHIDDeviceSetReport uses 9 bytes [0x01, d0..d7] when maxLen >= 9 or on S-series / open-ms2130,
        // and 8 bytes [d0..d7] on older descriptors that omit the report ID byte. Try the natural size first, then fallback.
        let withID = [UInt8(0x01)] + padded
        let preferWithID = isS || maxLen >= 9
        let first = preferWithID ? withID : padded
        let second = preferWithID ? padded : withID

        if first.withUnsafeBufferPointer({ ptr in
            IOHIDDeviceSetReport(dev, kIOHIDReportTypeFeature, 1, ptr.baseAddress!, first.count)
        }) == kIOReturnSuccess {
            return true
        }
        return second.withUnsafeBufferPointer({ ptr in
            IOHIDDeviceSetReport(dev, kIOHIDReportTypeFeature, 1, ptr.baseAddress!, second.count)
        }) == kIOReturnSuccess
    }

    private func hidGet(_ dev: IOHIDDevice, isS: Bool, maxLen: Int) -> [UInt8]? {
        let cap = max(64, maxLen + 1)
        var buf = [UInt8](repeating: 0, count: cap)
        var len = CFIndex(isS ? 64 : max(8, maxLen))
        let r = buf.withUnsafeMutableBufferPointer { ptr in
            IOHIDDeviceGetReport(dev, kIOHIDReportTypeFeature, 1, ptr.baseAddress!, &len)
        }
        guard r == kIOReturnSuccess, len >= 8 else { return nil }
        if (isS || len >= 9) && buf[0] == 0x01 {
            return Array(buf[1..<9])
        }
        return Array(buf[0..<8])
    }

    private func openFwConfig(_ dev: IOHIDDevice, isS: Bool, maxLen: Int, key: UInt8, set: Bool, val: UInt8) -> Int {
        guard hidSet(dev, isS: isS, maxLen: maxLen, cmd: [0xA2, key, set ? 1 : 0, val]),
              let resp = hidGet(dev, isS: isS, maxLen: maxLen),
              resp[0] == 0xA2, resp[1] == key, resp[3] == 1
        else { return -1 }
        return Int(resp[2])
    }

    private func readReg(_ dev: IOHIDDevice, isS: Bool, maxLen: Int, addr: UInt16) -> UInt8? {
        guard hidSet(dev, isS: isS, maxLen: maxLen, cmd: [0xB5, UInt8(addr >> 8), UInt8(addr & 0xFF)]),
              let resp = hidGet(dev, isS: isS, maxLen: maxLen)
        else { return nil }
        return resp[3]
    }

    private func writeReg(_ dev: IOHIDDevice, isS: Bool, maxLen: Int, addr: UInt16, val: UInt8) -> Bool {
        hidSet(dev, isS: isS, maxLen: maxLen, cmd: [0xB6, UInt8(addr >> 8), UInt8(addr & 0xFF), val])
    }

    private func readU16LE(_ dev: IOHIDDevice, isS: Bool, maxLen: Int, addr: UInt16) -> UInt16? {
        guard let lo = readReg(dev, isS: isS, maxLen: maxLen, addr: addr),
              let hi = readReg(dev, isS: isS, maxLen: maxLen, addr: addr &+ 1)
        else { return nil }
        return UInt16(lo) | (UInt16(hi) << 8)
    }

    private func writeU16LE(_ dev: IOHIDDevice, isS: Bool, maxLen: Int, addr: UInt16, val: UInt16) -> Bool {
        writeReg(dev, isS: isS, maxLen: maxLen, addr: addr, val: UInt8(val & 0xFF))
            && writeReg(dev, isS: isS, maxLen: maxLen, addr: addr &+ 1, val: UInt8(val >> 8))
    }
}
