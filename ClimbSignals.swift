import AVFoundation
// On-device pose, camera-motion and speech observations for raw_climb.py.
import Foundation
import SoundAnalysis
import Vision

#if canImport(Speech)
  import Speech
#endif

struct Person: Codable {
  let joints: [String: [Double]]
  let shirt: [Double]
  let quality: Double
}
struct Frame: Codable {
  let t: Double
  let people: [Person]
  let shift: [Double]
  let cut: Bool
}
struct Sound: Codable { let start, end, voice, laughter: Double }
struct Phrase: Codable {
  let start, end: Double
  let text: String
}
struct AudioSignals: Codable {
  let sounds: [Sound]
  let phrases: [Phrase]
  let transcript: String
}

func writeJSON<T: Encodable>(_ value: T, _ path: String) throws {
  try JSONEncoder().encode(value).write(to: URL(fileURLWithPath: path), options: .atomic)
}
func log(_ message: String) { FileHandle.standardError.write(Data((message + "\n").utf8)) }
func failure(_ message: String) -> NSError {
  NSError(domain: "ClimbSignals", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

// A small oriented RGB image supplies shirt color and a coarse background registration.
struct Pixels {
  let w: Int, h: Int
  var bytes: [UInt8]
  init(_ image: CGImage) {
    let scale = 400.0 / Double(max(image.width, image.height))
    w = max(1, Int(Double(image.width) * scale))
    h = max(1, Int(Double(image.height) * scale))
    let width = w
    let height = h
    var buffer = [UInt8](repeating: 0, count: width * height * 4)
    buffer.withUnsafeMutableBytes { ptr in
      let ctx = CGContext(
        data: ptr.baseAddress, width: width, height: height, bitsPerComponent: 8,
        bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
      ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    }
    bytes = buffer
  }
  func pixel(_ x: Double, _ y: Double) -> Int {
    4 * (min(h - 1, max(0, Int(y * Double(h)))) * w + min(w - 1, max(0, Int(x * Double(w)))))
  }
  func shirt(_ j: [String: [Double]]) -> [Double] {
    guard let hip = j["root"], let neck = j["neck"] else { return [] }
    let x = (hip[0] + neck[0]) / 2
    let y = (hip[1] + neck[1]) / 2
    let dx = abs((j["ls"] ?? neck)[0] - (j["rs"] ?? neck)[0]) * 0.20
    let dy = max(0.002, abs(hip[1] - neck[1]) * 0.17)
    var channels = [[Int]](repeating: [], count: 3)
    for i in -1...1 {
      for k in -1...1 {
        let p = pixel(x + Double(i) * dx, y + Double(k) * dy)
        for c in 0..<3 { channels[c].append(Int(bytes[p + c])) }
      }
    }
    return channels.map { Double($0.sorted()[4]) / 255 }
  }
  func background() -> [Int] {
    var g = [Int]()
    g.reserveCapacity(64 * 48)
    for y in 0..<48 {
      for x in 0..<64 {
        let p = pixel((Double(x) + 0.5) / 64, (Double(y) + 0.5) / 48)
        g.append((Int(bytes[p]) + 2 * Int(bytes[p + 1]) + Int(bytes[p + 2])) / 4)
      }
    }
    return g
  }
}
func registration(_ a: [Int], _ b: [Int]) -> ([Double], Bool) {
  if a.isEmpty { return ([0, 0], false) }
  var best = Double.infinity
  var bx = 0
  var by = 0
  for dy in -3...3 {
    for dx in -3...3 {
      var e = 0
      var n = 0
      for y in stride(from: 4, to: 44, by: 2) {
        for x in stride(from: 4, to: 60, by: 2) {
          e += min(70, abs(a[y * 64 + x] - b[(y + dy) * 64 + x + dx]))
          n += 1
        }
      }
      let score = Double(e) / Double(n) + 0.8 * Double(abs(dx) + abs(dy))
      if score < best {
        best = score
        bx = dx
        by = dy
      }
    }
  }
  return best > 24 ? ([0, 0], true) : ([Double(bx) / 64, Double(by) / 48], false)
}

let joints: [(String, VNHumanBodyPoseObservation.JointName)] = [
  ("root", .root), ("neck", .neck), ("nose", .nose), ("ls", .leftShoulder), ("rs", .rightShoulder),
  ("le", .leftElbow), ("re", .rightElbow), ("lw", .leftWrist), ("rw", .rightWrist),
  ("lh", .leftHip), ("rh", .rightHip), ("lk", .leftKnee), ("rk", .rightKnee),
  ("la", .leftAnkle), ("ra", .rightAnkle),
]
func detect(_ image: CGImage, pixels: Pixels, focus: [CGRect]) throws -> [Person] {
  let width = Double(image.width)
  let height = Double(image.height)
  let full = CGRect(x: 0, y: 0, width: width, height: height)
  // Overlap the tiles to recover small, partially occluded bodies on a distant wall.
  var regions = [full]
  for k in 0..<3 {
    let start = Double(k) * 0.28
    regions.append(
      height >= width
        ? CGRect(x: 0, y: start * height, width: width, height: 0.44 * height)
        : CGRect(x: start * width, y: 0, width: 0.44 * width, height: height))
  }
  // Give small climbers a second pass at a scale where hands and feet are visible.
  // The search follows the previous upper-wall detections, never floor activity.
  regions += focus
  var candidates = [Person]()
  for region in regions {
    let rect = region.integral.intersection(full)
    guard let crop = image.cropping(to: rect) else { continue }
    let request = VNDetectHumanBodyPoseRequest()
    try VNImageRequestHandler(cgImage: crop).perform([request])
    for o in request.results ?? [] {
      let points = try o.recognizedPoints(.all)
      var j = [String: [Double]]()
      var sum = 0.0
      for (key, name) in joints {
        if let p = points[name], p.confidence >= 0.16 {
          j[key] = [
            (rect.minX + p.x * rect.width) / width, (rect.minY + (1 - p.y) * rect.height) / height,
          ]
          sum += Double(p.confidence)
        }
      }
      if j["root"] == nil, let l = j["lh"], let r = j["rh"] {
        j["root"] = [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2]
      }
      if j["neck"] == nil, let l = j["ls"], let r = j["rs"] {
        j["neck"] = [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2]
      }
      guard j["root"] != nil, j.count >= 5 else { continue }
      candidates.append(
        Person(joints: j, shirt: pixels.shirt(j), quality: sum / Double(joints.count)))
    }
  }
  var unique = [Person]()
  for p in candidates.sorted(by: { $0.quality > $1.quality }) {
    let a = p.joints["root"]!
    let neck = p.joints["neck"] ?? a
    let tol = max(0.012, 0.70 * hypot((neck[0] - a[0]) * width / height, neck[1] - a[1]))
    if !unique.contains(where: {
      let b = $0.joints["root"]!
      return hypot((a[0] - b[0]) * width / height, a[1] - b[1]) < tol
    }) {
      unique.append(p)
    }
  }
  return unique
}

struct SearchWindow {
  let rect: CGRect
  let time: Double
}

func updateSearch(_ previous: [SearchWindow], _ people: [Person], _ image: CGImage, _ now: Double)
  -> [SearchWindow] {
  let w = Double(image.width), h = Double(image.height)
  var windows = [SearchWindow]()
  for p in people {
    guard let hip = p.joints["root"], hip[1] < 0.74 else { continue }
    let span = p.joints.values.map { $0[1] }
    let size = (span.max()! - span.min()!) * h
    guard size < min(w, h) * 0.34, size > 0.035 * h else { continue }
    let side = min(min(w, h), max(0.18 * h, size * 2.25))
    let x = max(0, min(w - side, hip[0] * w - 0.5 * side))
    let y = max(0, min(h - side, hip[1] * h - 0.54 * side))
    let rect = CGRect(x: x, y: y, width: side, height: side)
    windows.append(SearchWindow(rect: rect, time: now))
  }
  for old in previous where now - old.time < 20 {
    if !windows.contains(where: { $0.rect.contains(CGPoint(x: old.rect.midX, y: old.rect.midY)) }) {
      windows.append(old)
    }
  }
  return Array(windows.prefix(3))
}
func vision(_ path: String, _ out: String) throws {
  let asset = AVURLAsset(url: URL(fileURLWithPath: path))
  let gen = AVAssetImageGenerator(asset: asset)
  let duration = asset.duration.seconds
  guard duration > 0, duration.isFinite else { throw failure("Cannot read the video duration.") }
  gen.appliesPreferredTrackTransform = true
  gen.maximumSize = CGSize(width: 960, height: 960)
  gen.requestedTimeToleranceBefore = CMTime(seconds: 0.46, preferredTimescale: 600)
  gen.requestedTimeToleranceAfter = gen.requestedTimeToleranceBefore
  var frames = [Frame]()
  var last = [Int]()
  var lastT = -2.0
  var windows = [SearchWindow]()
  var missed = 0
  for s in 0..<Int(ceil(duration)) {
    try autoreleasepool {
      var t = CMTime.zero
      let im: CGImage
      do {
        im = try gen.copyCGImage(
          at: CMTime(seconds: Double(s), preferredTimescale: 600), actualTime: &t)
      } catch {
        missed += 1
        if missed >= 5 && frames.isEmpty { throw error }
        return
      }
      if t.seconds <= lastT { return }
      let pix = Pixels(im)
      let bg = pix.background()
      let (shift, cut) = registration(last, bg)
      if cut || t.seconds - lastT > 4 { windows = [] }
      let people = try detect(im, pixels: pix, focus: windows.map { $0.rect })
      windows = updateSearch(windows, people, im, t.seconds)
      frames.append(
        Frame(
          t: t.seconds, people: people, shift: shift,
          cut: cut || t.seconds - lastT > 4))
      last = bg
      lastT = t.seconds
    }
    if (s + 1) % 120 == 0 { log("Analyzed poses through \(s+1) of \(Int(duration)) seconds") }
  }
  guard !frames.isEmpty && missed < max(4, Int(duration) / 3) else {
    throw failure("Too many unreadable video frames.")
  }
  try writeJSON(frames, out)
}

final class Observer: NSObject, SNResultsObserving {
  var sounds = [Sound](), error: Error?
  func request(_ request: SNRequest, didProduce result: SNResult) {
    guard let r = result as? SNClassificationResult else { return }
    var voice = 0.0
    var laugh = 0.0
    for c in r.classifications.prefix(15) {
      if ["speech", "chatter", "conversation", "babble"].contains(c.identifier) {
        voice = max(voice, c.confidence)
      }
      if ["laughter", "chuckle_chortle", "giggling"].contains(c.identifier) {
        laugh = max(laugh, c.confidence)
      }
    }
    sounds.append(
      Sound(
        start: r.timeRange.start.seconds, end: r.timeRange.end.seconds, voice: voice,
        laughter: laugh))
  }
  func request(_ request: SNRequest, didFailWithError e: Error) { error = e }
}

#if compiler(>=6.2)
  @available(macOS 26, *)
  func phrases(_ path: String, _ language: String) async throws -> ([Phrase], String) {
    let locales = await SpeechTranscriber.installedLocales
    guard
      let locale = locales.first(where: {
        $0.identifier.replacingOccurrences(of: "_", with: "-").lowercased() == language.lowercased()
      })
        ?? locales.first(where: {
          $0.language.languageCode?.identifier
            == Locale(identifier: language).language.languageCode?.identifier
        })
    else { return ([], "acoustic cues (no installed transcript model for \(language))") }
    let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let collect = Task { () throws -> [Phrase] in
      var output = [Phrase]()
      for try await item in transcriber.results where item.isFinal {
        output.append(
          Phrase(
            start: item.range.start.seconds, end: item.range.end.seconds,
            text: String(item.text.characters)))
      }
      return output
    }
    do {
      let input = try AVAudioFile(forReading: URL(fileURLWithPath: path))
      _ = try await analyzer.analyzeSequence(from: input)
      try await analyzer.finalizeAndFinishThroughEndOfInput()
      return (try await collect.value, "on-device transcript (\(locale.identifier))")
    } catch {
      collect.cancel()
      await analyzer.cancelAndFinishNow()
      throw error
    }
  }
#endif
func sound(_ path: String, _ out: String, _ language: String) async throws {
  let analyzer = try SNAudioFileAnalyzer(url: URL(fileURLWithPath: path))
  let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
  request.windowDuration = CMTime(seconds: 1.5, preferredTimescale: 600)
  request.overlapFactor = 0.5
  let observer = Observer()
  try analyzer.add(request, withObserver: observer)
  _ = await analyzer.analyze()
  if let e = observer.error { throw e }
  var words = [Phrase]()
  var mode = "acoustic cues"
  #if compiler(>=6.2)
    if #available(macOS 26, *), language != "off" {
      do { (words, mode) = try await phrases(path, language) } catch {
        mode = "acoustic cues (on-device transcription unavailable: \(error.localizedDescription))"
      }
    }
  #endif
  try writeJSON(AudioSignals(sounds: observer.sounds, phrases: words, transcript: mode), out)
}

@main struct Main {
  static func main() async {
    let a = CommandLine.arguments
    do {
      guard a.count >= 4 else { throw failure("Expected vision|audio INPUT OUTPUT [language].") }
      switch a[1] {
      case "vision": try vision(a[2], a[3])
      case "audio": try await sound(a[2], a[3], a.count > 4 ? a[4] : "en-US")
      default: throw failure("Unknown analyzer.")
      }
    } catch {
      log(error.localizedDescription)
      exit(1)
    }
  }
}
