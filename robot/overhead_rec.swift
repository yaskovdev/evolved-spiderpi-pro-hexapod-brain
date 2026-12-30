// Records the overhead camera at its largest frame of 24 fps or more (ffmpeg picks a Canyon CNS-CWC5's 5 fps format), or
// saves one frame when OUT ends in .jpg: swiftc -O robot/overhead_rec.swift -o /tmp/rec && /tmp/rec OUT.mov SECONDS
// [CAMERA] (Ctrl-C or SIGINT stops it; CAMERA a part of the camera's name, default Canyon). An iPhone (CAMERA iPhone,
// Continuity Camera; locked, on a tripod) is set to its widest lens (Apple's 0.5x): 4:3, 1920x1440, recorded at about 24
// fps; at about 1.3 m it sees about 3.5 x 2.7 m of floor. A fourth argument names a rolling supervision JPEG.
import AVFoundation
import AppKit
import CoreImage
import Foundation
let out = URL(fileURLWithPath: CommandLine.arguments[1])
let seconds = Double(CommandLine.arguments[2])!
let name = CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "Canyon"
let preview = CommandLine.arguments.count > 4 ? URL(fileURLWithPath: CommandLine.arguments[4]) : nil
let devs = AVCaptureDevice.DiscoverySession(deviceTypes: [.external, .continuityCamera], mediaType: .video,
    position: .unspecified).devices
// An iPhone also offers its Desk View, a cropped view of the desk below it.
guard let dev = devs.first(where: { $0.localizedName.contains(name) && !$0.localizedName.contains("стола")
        && !$0.localizedName.contains("Desk") }) else {
    print("no camera named", name, "among", devs.map { $0.localizedName }); exit(1)
}
func area(_ f: AVCaptureDevice.Format) -> Int32 {
    let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
    return d.width * d.height
}
func rate(_ f: AVCaptureDevice.Format) -> Double { f.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 0 }
let fmt = dev.formats.filter { rate($0) >= 24 }.max { (area($0), rate($0)) < (area($1), rate($1)) }!
let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
let session = AVCaptureSession()
session.beginConfiguration()
session.addInput(try! AVCaptureDeviceInput(device: dev))
let file = AVCaptureMovieFileOutput()
let frames = AVCaptureVideoDataOutput()
let still = out.pathExtension.lowercased() == "jpg"
class Grab: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    var n = 0
    var keep = true
    func captureOutput(_ o: AVCaptureOutput, didOutput b: CMSampleBuffer, from c: AVCaptureConnection) {
        // Of the format set, and past the first second of it, so exposure and focus have settled.
        let b0 = CMSampleBufferGetImageBuffer(b)!
        guard CVPixelBufferGetHeight(b0) == Int(dims.height) else { return }
        n += 1
        guard keep ? n == 45 : (preview != nil && n % 4 == 0) else { return }
        let rep = NSBitmapImageRep(ciImage: CIImage(cvPixelBuffer: b0))
        if !keep, let path = preview {
            try? rep.representation(using: .jpeg, properties: [:])?.write(to: path, options: .atomic)
            return
        }
        try! rep.representation(using: .jpeg, properties: [:])!.write(to: out)
        print("saved", rep.pixelsWide, rep.pixelsHigh); exit(0)
    }
}
let grab = Grab()
if still {
    frames.setSampleBufferDelegate(grab, queue: DispatchQueue(label: "frames"))
    session.addOutput(frames)
} else {
    session.addOutput(file)
}
session.commitConfiguration()
session.startRunning()
// The format and zoom are set once the session runs: committing it puts back its preset's format. The camera now and
// then keeps its old format; set again, it changes.
let r = fmt.videoSupportedFrameRateRanges.max { $0.maxFrameRate < $1.maxFrameRate }!
func apply() {
    try! dev.lockForConfiguration()
    dev.activeFormat = fmt
    dev.activeVideoMinFrameDuration = r.minFrameDuration
    dev.activeVideoMaxFrameDuration = r.minFrameDuration
    // macOS hides videoZoomFactor but has it for an iPhone; its least is the widest lens.
    if dev.responds(to: NSSelectorFromString("minAvailableVideoZoomFactor")) {
        dev.setValue(dev.value(forKey: "minAvailableVideoZoomFactor"), forKey: "videoZoomFactor")
    }
    dev.unlockForConfiguration()
}
apply()
print("camera", dev.localizedName, dims.width, dims.height, r.maxFrameRate); fflush(stdout)
if still {
    for t in [4.0, 8.0] { DispatchQueue.main.asyncAfter(deadline: .now() + t) { if grab.n == 0 { apply() } } }
    DispatchQueue.main.asyncAfter(deadline: .now() + 15) { print("no frame"); exit(1) }
    RunLoop.main.run()
}
class D: NSObject, AVCaptureFileOutputRecordingDelegate {
    func fileOutput(_ o: AVCaptureFileOutput, didStartRecordingTo u: URL, from c: [AVCaptureConnection]) {
        print("start", Date().timeIntervalSince1970, r.maxFrameRate); fflush(stdout)
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { o.stopRecording() }
    }
    func fileOutput(_ o: AVCaptureFileOutput, didFinishRecordingTo u: URL, from c: [AVCaptureConnection], error: Error?) {
        if let e = error { print("finished:", e.localizedDescription) }
        exit(0)
    }
}
let d = D()
try? FileManager.default.removeItem(at: out)
// The camera takes a second or two to change its format; a recording begun before then stops short.
let probe = AVCaptureVideoDataOutput()
probe.setSampleBufferDelegate(grab, queue: DispatchQueue(label: "frames"))
grab.keep = false
session.addOutput(probe)
for _ in 0..<5 where grab.n == 0 {
    Thread.sleep(forTimeInterval: 3)
    if grab.n == 0 { apply() }
}
if grab.n == 0 { print("the camera keeps its old format"); exit(1) }
file.startRecording(to: out, recordingDelegate: d)
signal(SIGINT, SIG_IGN)
let src = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
src.setEventHandler { print("stop", Date().timeIntervalSince1970); fflush(stdout); file.stopRecording() }
src.resume()
RunLoop.main.run()
