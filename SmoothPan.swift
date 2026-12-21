// Render a floating-point crop in display orientation. Writing NV12 to FFmpeg
// keeps audio, grade and the single final H.264 encode in the usual pipeline.
import AVFoundation
import CoreImage
import Foundation

struct Pan: Decodable {
    let start: Double
    let rate, width, height: Int
    let fraction: Double
    let centers: [[Double]]
}

func failure(_ message: String) -> NSError {
    NSError(domain: "SmoothPan", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func writeFrame(_ frame: CVPixelBuffer) throws {
    CVPixelBufferLockBaseAddress(frame, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(frame, .readOnly) }
    let width = CVPixelBufferGetWidth(frame)
    for plane in 0..<2 {
        let stride = CVPixelBufferGetBytesPerRowOfPlane(frame, plane)
        let height = CVPixelBufferGetHeightOfPlane(frame, plane)
        guard let ptr = CVPixelBufferGetBaseAddressOfPlane(frame, plane) else {
            throw failure("Missing YUV plane.")
        }
        for row in 0..<height {
            if fwrite(ptr.advanced(by: row*stride), 1, width, stdout) != width {
                throw failure("FFmpeg closed the picture pipe.")
            }
        }
    }
}

func render(_ source: URL, _ pan: Pan) throws {
    let asset = AVURLAsset(url: source)
    guard let track = asset.tracks(withMediaType: .video).first else {
        throw failure("No readable video track.")
    }
    let reader = try AVAssetReader(asset: asset)
    let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    let stream = AVAssetReaderTrackOutput(track: track,
        outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: format])
    stream.alwaysCopiesSampleData = false
    reader.add(stream)
    let seconds = Double(pan.centers.count) / Double(pan.rate)
    reader.timeRange = CMTimeRange(start: CMTime(seconds: pan.start, preferredTimescale: 60000),
                                   duration: CMTime(seconds: seconds, preferredTimescale: 60000))
    guard reader.startReading() else { throw reader.error ?? failure("Video reader failed.") }

    let context = CIContext(options: [.cacheIntermediates: false, .workingColorSpace: NSNull()])
    var dest: CVPixelBuffer?
    let attrs = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]]
    guard CVPixelBufferCreate(nil, pan.width, pan.height, format, attrs as CFDictionary, &dest)
        == kCVReturnSuccess, let dest = dest else { throw failure("Cannot allocate pan frame.") }
    let bounds = CGRect(x: 0, y: 0, width: pan.width, height: pan.height)
    // AVFoundation uses y-down coordinates, Core Image uses y-up.
    let flip = CGAffineTransform(scaleX: 1, y: -1)
    let orient = flip.concatenating(track.preferredTransform).concatenating(flip)
    var current = stream.copyNextSampleBuffer()
    var next = stream.copyNextSampleBuffer()
    for (i, xy) in pan.centers.enumerated() {
        try autoreleasepool {
            let t = pan.start + Double(i) / Double(pan.rate)
            // Select by timestamps rather than index for variable-rate phone video.
            while let a = current, let b = next,
                  (CMSampleBufferGetPresentationTimeStamp(a).seconds +
                   CMSampleBufferGetPresentationTimeStamp(b).seconds) * 0.5 <= t {
                current = b
                next = stream.copyNextSampleBuffer()
            }
            guard let sample = current, let pixels = CMSampleBufferGetImageBuffer(sample),
                  abs(CMSampleBufferGetPresentationTimeStamp(sample).seconds - t) < 0.25 else {
                throw reader.error ?? failure("Gap in source at \(t) seconds.")
            }
            let image = CIImage(cvPixelBuffer: pixels).transformed(by: orient)
            let rect = image.extent
            // Zoom frames also specify a crop size. Constant pans and the
            // small match-cut previews use the shot's original fraction.
            let fraction = xy.count == 3 ? xy[2] : pan.fraction
            let sx = bounds.width / (rect.width * fraction)
            let sy = bounds.height / (rect.height * fraction)
            let x = rect.minX + rect.width * xy[0]
            let y = rect.minY + rect.height * (1-xy[1])
            let transform = CGAffineTransform(a: sx, b: 0, c: 0, d: sy,
                                               tx: bounds.midX - sx*x, ty: bounds.midY - sy*y)
            let result = image.clampedToExtent().transformed(by: transform).cropped(to: bounds)
            context.render(result, to: dest, bounds: bounds, colorSpace: nil)
            try writeFrame(dest)
        }
    }
    if let error = reader.error { throw error }
}

do {
    let args = CommandLine.arguments
    let data = try Data(contentsOf: URL(fileURLWithPath: args[2]))
    try render(URL(fileURLWithPath: args[1]), JSONDecoder().decode(Pan.self, from: data))
} catch {
    FileHandle.standardError.write(Data("Smooth pan: \(error.localizedDescription)\n".utf8))
    exit(1)
}
