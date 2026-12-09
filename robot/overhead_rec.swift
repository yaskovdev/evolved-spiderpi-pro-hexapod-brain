// Records the overhead camera (Canyon CNS-CWC5) at 1080p and about 24 fps, which ffmpeg cannot (it picks a 5 fps
// format): swiftc -O robot/overhead_rec.swift -o /tmp/rec && /tmp/rec OUT.mov SECONDS (Ctrl-C or SIGINT stops it).
import AVFoundation
import Foundation
let out = URL(fileURLWithPath: CommandLine.arguments[1])
let seconds = Double(CommandLine.arguments[2])!
let dev = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified)
    .devices.first { $0.localizedName.contains("Canyon") }!
let fmt = dev.formats.first {
    let d = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
    return d.width == 1920 && d.height == 1080 &&
        CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
}!
let session = AVCaptureSession()
session.beginConfiguration()
session.addInput(try! AVCaptureDeviceInput(device: dev))
try! dev.lockForConfiguration()
dev.activeFormat = fmt
let r = fmt.videoSupportedFrameRateRanges.max { $0.maxFrameRate < $1.maxFrameRate }!
dev.activeVideoMinFrameDuration = r.minFrameDuration
dev.activeVideoMaxFrameDuration = r.minFrameDuration
dev.unlockForConfiguration()
let file = AVCaptureMovieFileOutput()
session.addOutput(file)
session.commitConfiguration()
class D: NSObject, AVCaptureFileOutputRecordingDelegate {
    func fileOutput(_ o: AVCaptureFileOutput, didFinishRecordingTo u: URL, from c: [AVCaptureConnection], error: Error?) {
        if let e = error { print("finished:", e.localizedDescription) }
        exit(0)
    }
}
let d = D()
session.startRunning()
try? FileManager.default.removeItem(at: out)
file.startRecording(to: out, recordingDelegate: d)
print("start", Date().timeIntervalSince1970, r.maxFrameRate); fflush(stdout)
signal(SIGINT, SIG_IGN)
let src = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
src.setEventHandler { print("stop", Date().timeIntervalSince1970); fflush(stdout); file.stopRecording() }
src.resume()
DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { print("stop", Date().timeIntervalSince1970); fflush(stdout); file.stopRecording() }
dispatchMain()
