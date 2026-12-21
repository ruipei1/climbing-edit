// Render a floating-point crop in display orientation. Writing NV12 to FFmpeg
// keeps audio, grade and the single final H.264 encode in the usual pipeline.
import AVFoundation
import CoreImage
import Foundation
import simd

struct Pan: Decodable {
    let start: Double
    let rate, width, height: Int
    let fraction: Double
    let centers: [[Double]]
    let blends: [Blend]?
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

// Render the same moving crop at two source times. Each shot owns exactly
// half of the transition. The timeline and the audio clock stay unchanged.
struct Blend: Decodable {
    let start: Int
    let count: Int
    let other: Double
    let incoming: Bool
}

// Two-sided pyramidal Lucas-Kanade. A displacement describes the motion
// from a to b at the midpoint, so neither camera view is the reference.
// Estimate on luma, then use the same field for both NV12 planes.
typealias Vector = SIMD2<Float>

struct Grid {
    let w, h: Int
    @inline(__always)
    func sample<T: SIMD>(_ pixels: [T], _ pos: Vector) -> T where T.Scalar == Float {
        let x = min(Float(w-1), max(0, pos.x)), y = min(Float(h-1), max(0, pos.y))
        let i = min(w-2, Int(x)), j = min(h-2, Int(y))
        let dx = x-Float(i), dy = y-Float(j)
        let k = j*w+i
        let upper = pixels[k]*(1-dx) + pixels[k+1]*dx
        let lower = pixels[k+w]*(1-dx) + pixels[k+w+1]*dx
        return upper*(1-dy) + lower*dy
    }

    // Separable box sums for the local normal equations and regularization.
    func box<T: SIMD>(_ values: [T], radius: Int) -> [T] where T.Scalar == Float {
        var tmp = [T](repeating: .zero, count: values.count), result = tmp
        for y in 0..<h {
            var sum = values[y*w]*Float(radius)
            for x in -radius..<w {
                sum += values[y*w+min(w-1,x+radius)]
                if x >= 0 {
                    tmp[y*w+x] = sum
                    sum -= values[y*w+max(0,x-radius)]
                }
            }
        }
        for x in 0..<w {
            var sum = tmp[x]*Float(radius)
            for y in -radius..<h {
                sum += tmp[min(h-1,y+radius)*w+x]
                if y >= 0 {
                    result[y*w+x] = sum
                    sum -= tmp[max(0,y-radius)*w+x]
                }
            }
        }
        return result
    }

    func solve(_ pair: [Vector], depth: Int) -> [Vector] {
        var field = [Vector](repeating: .zero, count: pair.count)
        if depth > 0 && min(w,h) >= 32 {
            let coarse = Grid(w: w/2, h: h/2)
            var small = [Vector](repeating: .zero, count: coarse.w*coarse.h)
            for y in 0..<coarse.h {
                for x in 0..<coarse.w {
                    let i = 2*(y*w+x)
                    small[y*coarse.w+x] = (pair[i]+pair[i+1]+pair[i+w]+pair[i+w+1])*0.25
                }
            }
            let v = coarse.solve(small, depth: depth-1)
            for y in 0..<h {
                for x in 0..<w {
                    field[y*w+x] = 2*coarse.sample(v, Vector(Float(x),Float(y))*0.5-0.25)
                }
            }
        }
        var warped = pair
        var products = [SIMD8<Float>](repeating: .zero, count: pair.count)
        for _ in 0..<3 {
            for y in 0..<h {
                for x in 0..<w {
                    let i = y*w+x
                    let p = Vector(Float(x), Float(y)), d = field[i]*0.5
                    warped[i] = Vector(sample(pair,p-d).x, sample(pair,p+d).y)
                }
            }
            for y in 1..<(h-1) {
                for x in 1..<(w-1) {
                    let i = y*w+x
                    let dx = (warped[i+1]-warped[i-1]).sum()*0.25
                    let dy = (warped[i+w]-warped[i-w]).sum()*0.25
                    let dt = warped[i].x-warped[i].y
                    products[i] = SIMD8(dx*dx, dx*dy, dy*dy, dx*dt, dy*dt, 0, 0, 0)
                }
            }
            let sums = box(products, radius: 3)
            for i in field.indices {
                let s = sums[i]
                let xx = s[0]+320, xy = s[1], yy = s[2]+320
                let v = Vector(yy*s[3]-xy*s[4], xx*s[4]-xy*s[3])/(xx*yy-xy*xy)
                field[i] += v/max(1,simd_length(v)/1.25)
            }
            field = box(field,radius: 2).map { $0/25 }
        }
        return field
    }
}

func displacement(_ a: CVPixelBuffer, _ b: CVPixelBuffer, _ grid: Grid) -> [Vector] {
    let left = CVPixelBufferGetBaseAddressOfPlane(a,0)!.assumingMemoryBound(to: UInt8.self)
    let right = CVPixelBufferGetBaseAddressOfPlane(b,0)!.assumingMemoryBound(to: UInt8.self)
    let ls = CVPixelBufferGetBytesPerRowOfPlane(a,0), rs = CVPixelBufferGetBytesPerRowOfPlane(b,0)
    var pair = [Vector](repeating: .zero, count: grid.w*grid.h)
    for y in 0..<grid.h {
        for x in 0..<grid.w {
            let i = 2*(y*ls+x), j = 2*(y*rs+x)
            let l = Int(left[i])+Int(left[i+1])+Int(left[i+ls])+Int(left[i+ls+1])
            let r = Int(right[j])+Int(right[j+1])+Int(right[j+rs])+Int(right[j+rs+1])
            pair[y*grid.w+x] = Vector(Float(l),Float(r))*0.25
        }
    }
    return grid.solve(pair, depth: 3)
}

func interpolate(_ a: CVPixelBuffer, _ b: CVPixelBuffer,
                 _ dest: CVPixelBuffer, _ t: Float) throws {
    let inputs = [a, b]
    for p in inputs { CVPixelBufferLockBaseAddress(p, .readOnly) }
    CVPixelBufferLockBaseAddress(dest, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dest, [])
        for p in inputs { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
    }
    let u = t*t*(3-2*t)
    let grid = Grid(w: CVPixelBufferGetWidth(a)/2, h: CVPixelBufferGetHeight(a)/2)
    guard grid.w >= 4, grid.h >= 4 else {
        throw failure("Motion interpolation needs a frame of at least 8x8 pixels.")
    }
    let field = displacement(a, b, grid)
    for plane in 0...1 {
        // NV12 has full-size Y and half-size interleaved CbCr.
        let step = plane+1
        let w = CVPixelBufferGetWidthOfPlane(dest, plane)
        let h = CVPixelBufferGetHeightOfPlane(dest, plane)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(dest, plane)
        func data(_ p: CVPixelBuffer) -> UnsafeMutablePointer<UInt8> {
            CVPixelBufferGetBaseAddressOfPlane(p, plane)!.assumingMemoryBound(to: UInt8.self)
        }
        let left = data(a), right = data(b), out = data(dest)
        let ls = CVPixelBufferGetBytesPerRowOfPlane(a, plane)
        let rs = CVPixelBufferGetBytesPerRowOfPlane(b, plane)
        @inline(__always)
        func read(_ p: UnsafeMutablePointer<UInt8>, _ row: Int,
                  _ pos: SIMD2<Float>, _ c: Int) -> Float {
            let x = min(Float(w-1), max(0, pos.x)), y = min(Float(h-1), max(0, pos.y))
            let i = min(w-2, Int(x)), j = min(h-2, Int(y))
            let dx = x-Float(i), dy = y-Float(j)
            let k = j*row+i*step+c
            let top = Float(p[k])*(1-dx) + Float(p[k+step])*dx
            let bottom = Float(p[k+row])*(1-dx) + Float(p[k+row+step])*dx
            return top*(1-dy) + bottom*dy
        }
        for y in 0..<h {
            for x in 0..<w {
                let pos = Vector(Float(x), Float(y))
                let v = plane == 0 ? grid.sample(field,pos*0.5-0.25)*2 : field[y*w+x]
                let distance = simd_length(v)
                let delta = distance > 0.25 && distance < Float(w)*0.08 ? v : .zero
                for c in 0..<step {
                    let l = read(left, ls, pos-delta*u, c)
                    let r = read(right, rs, pos+delta*(1-u), c)
                    // Limit double contours where a hand uncovers the wall.
                    let blend = min(1, max(0, 0.5+(u-0.5)*min(5,1+abs(r-l)/18)))
                    out[y*stride+x*step+c] = UInt8(clamping: Int((l+(r-l)*blend).rounded()))
                }
            }
        }
    }
}


final class Frames {
    let reader: AVAssetReader
    let stream: AVAssetReaderTrackOutput
    var current, next: CMSampleBuffer?

    init(_ asset: AVAsset, _ track: AVAssetTrack, _ start: Double, _ seconds: Double) throws {
        reader = try AVAssetReader(asset: asset)
        let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        stream = AVAssetReaderTrackOutput(track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: format])
        stream.alwaysCopiesSampleData = false
        reader.add(stream)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 60000),
                                       duration: CMTime(seconds: seconds, preferredTimescale: 60000))
        guard reader.startReading() else { throw reader.error ?? failure("Video reader failed.") }
        current = stream.copyNextSampleBuffer()
        next = stream.copyNextSampleBuffer()
    }

    func pixels(at t: Double) throws -> CVPixelBuffer {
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
        return pixels
    }
}

func render(_ source: URL, _ pan: Pan) throws {
    let asset = AVURLAsset(url: source)
    guard let track = asset.tracks(withMediaType: .video).first else {
        throw failure("No readable video track.")
    }
    let rate = Double(pan.rate)
    let primary = try Frames(asset, track, pan.start, Double(pan.centers.count)/rate)
    var secondary: Frames?
    let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    let context = CIContext(options: [.cacheIntermediates: false, .workingColorSpace: NSNull()])
    func buffer() throws -> CVPixelBuffer {
        var dest: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]]
        guard CVPixelBufferCreate(nil, pan.width, pan.height, format, attrs as CFDictionary, &dest)
            == kCVReturnSuccess, let dest = dest else { throw failure("Cannot allocate pan frame.") }
        return dest
    }
    let dest = try buffer()
    var alt, mixed: CVPixelBuffer?
    let bounds = CGRect(x: 0, y: 0, width: pan.width, height: pan.height)
    // AVFoundation uses y-down coordinates, Core Image uses y-up.
    let flip = CGAffineTransform(scaleX: 1, y: -1)
    let orient = flip.concatenating(track.preferredTransform).concatenating(flip)
    for (i, xy) in pan.centers.enumerated() {
        try autoreleasepool {
            let t = pan.start + Double(i)/rate
            let pixels = try primary.pixels(at: t)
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
            guard let blend = pan.blends?.first(where: { i >= $0.start && i < $0.start+$0.count }) else {
                try writeFrame(dest)
                return
            }
            let k = i-blend.start
            if k == 0 {
                secondary = try Frames(asset, track, blend.other, Double(blend.count)/rate)
                if alt == nil { alt = try buffer(); mixed = try buffer() }
            }
            let other = try secondary!.pixels(at: blend.other+Double(k)/rate)
            let companion = CIImage(cvPixelBuffer: other).transformed(by: orient)
            let aligned = companion.clampedToExtent().transformed(by: transform).cropped(to: bounds)
            context.render(aligned, to: alt!, bounds: bounds, colorSpace: nil)
            let phase = Float(k+(blend.incoming ? blend.count : 0)+1)/Float(2*blend.count+1)
            let (a, b) = blend.incoming ? (alt!, dest) : (dest, alt!)
            try interpolate(a, b, mixed!, phase)
            try writeFrame(mixed!)
            if k+1 == blend.count { secondary = nil }
        }
    }
    if let error = primary.reader.error { throw error }
}

do {
    let args = CommandLine.arguments
    let data = try Data(contentsOf: URL(fileURLWithPath: args[2]))
    try render(URL(fileURLWithPath: args[1]), JSONDecoder().decode(Pan.self, from: data))
} catch {
    FileHandle.standardError.write(Data("Smooth pan: \(error.localizedDescription)\n".utf8))
    exit(1)
}
