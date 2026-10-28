// Copyright © 2024 Apple Inc.

import Foundation

struct Bigram: Hashable {
    let a: String
    let b: String

    init(_ s: String) {
        let pieces = s.split(separator: " ")
        precondition(pieces.count == 2, "BPEPair expected two pieces for '\(s)'")
        self.a = String(pieces[0])
        self.b = String(pieces[1])
    }

    init(_ a: String, _ b: String) {
        self.a = a
        self.b = b
    }

    init(_ v: (String, String)) {
        self.a = v.0
        self.b = v.1
    }
}

/// A CLIP tokenizer.
///
/// Ported from:
///
/// - https://github.com/ml-explore/mlx-examples/blob/main/stable_diffusion/stable_diffusion/tokenizer.py
/// - https://github.com/huggingface/transformers/blob/main/src/transformers/models/clip/tokenization_clip.py
///
/// Ideally this would be a tokenizer from `swift-transformers` but this is too special purpose to be representable in
/// what exists there (at time of writing).
public class CLIPTokenizer {

    /// Matched per Unicode scalar, like the Python `regex` module and Hugging
    /// Face `tokenizers` (Swift's default is per grapheme cluster).
    let pattern =
        #/<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/#
        .matchingSemantics(.unicodeScalar)
    let bpeRanks: [Bigram: Int]
    let vocabulary: [String: Int]

    let bos = "<|startoftext|>"
    let eos = "<|endoftext|>"

    public let bosToken: Int
    public let eosToken: Int

    var cache = [String: [String]]()

    /// Loads a Hugging Face-style CLIP tokenizer: `vocab.json` plus `merges.txt`
    /// (whose first line is a `#version` comment). The same BPE the Stable
    /// Diffusion text encoder and OpenAI CLIP use.
    public convenience init(vocabularyURL: URL, mergesURL: URL) throws {
        let vocabulary = try JSONDecoder().decode(
            [String: Int].self, from: Data(contentsOf: vocabularyURL))
        let merges = try String(contentsOf: mergesURL, encoding: .utf8)
            .components(separatedBy: .newlines)
            .dropFirst()
            .filter { !$0.isEmpty }
        self.init(merges: Array(merges), vocabulary: vocabulary)
    }

    public init(merges: [String], vocabulary: [String: Int]) {
        self.bpeRanks = Dictionary(
            uniqueKeysWithValues:
                merges
                .map { Bigram($0) }
                .enumerated()
                .map { ($0.element, $0.offset) })

        self.vocabulary = vocabulary
        self.cache[bos] = [bos]
        self.cache[eos] = [eos]
        self.bosToken = vocabulary[bos]!
        self.eosToken = vocabulary[eos]!
    }

    func bpe(text: String) -> [String] {
        if let result = cache[text] {
            return result
        }

        precondition(!text.isEmpty)

        var unigrams = text.dropLast().map { String($0) } + ["\(text.last!)</w>"]
        var uniqueBigrams = Set(zip(unigrams, unigrams.dropFirst()).map { Bigram($0) })

        // In every iteration try to merge the two most likely bigrams. If none
        // was merged we are done

        while !uniqueBigrams.isEmpty {
            let (bigram, _) =
                uniqueBigrams
                .map { ($0, bpeRanks[$0] ?? Int.max) }
                .min { $0.1 < $1.1 }!

            if bpeRanks[bigram] == nil {
                break
            }

            var newUnigrams = [String]()
            var skip = false

            for (a, b) in zip(unigrams, unigrams.dropFirst()) {
                if skip {
                    skip = false
                    continue
                }

                if Bigram(a, b) == bigram {
                    newUnigrams.append(a + b)
                    skip = true
                } else {
                    newUnigrams.append(a)
                }
            }

            if !skip, let last = unigrams.last {
                newUnigrams.append(last)
            }

            unigrams = newUnigrams
            uniqueBigrams = Set(zip(unigrams, unigrams.dropFirst()).map { Bigram($0) })
        }

        cache[text] = unigrams

        return unigrams
    }

    public func tokenize(text: String) -> [Int32] {
        // Hugging Face's CLIPTokenizer normalization: NFC, collapse whitespace
        // runs to one space, lowercase (in that order).
        let clean = text.precomposedStringWithCanonicalMapping
            .replacing(#/\s+/#.matchingSemantics(.unicodeScalar), with: " ")
            .lowercased()

        let words = clean.matches(of: pattern).map { String(clean[$0.range]) }

        // Byte-level BPE: each word's UTF-8 bytes become printable characters
        // (`bytes_to_unicode`), so every character -- "é", "—", emoji -- has
        // vocabulary entries instead of being dropped. Printable ASCII maps to
        // itself, so ASCII words are unchanged.
        let bpeTokens = words.flatMap { word in
            bpe(text: word.utf8.map { Self.byteEncoder[Int($0)] }.joined())
        }

        // Map to token ids and return. After the byte-level step every symbol
        // is in the vocabulary; a miss would mean a corrupt vocab.json.
        let result = [bosToken] + bpeTokens.compactMap { vocabulary[$0] } + [eosToken]

        return result.map { Int32($0) }
    }

    /// GPT-2/CLIP `bytes_to_unicode`: printable Latin-1 bytes map to themselves,
    /// the rest to U+0100 onward, so every byte is one visible, non-combining
    /// character (one grapheme, which `bpe(text:)` relies on).
    static let byteEncoder: [String] = {
        var bytes = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var codePoints = bytes
        var next = 0
        for byte in 0 ..< 256 where !bytes.contains(byte) {
            bytes.append(byte)
            codePoints.append(256 + next)
            next += 1
        }
        var table = [String](repeating: "", count: 256)
        for (byte, codePoint) in zip(bytes, codePoints) {
            table[byte] = String(Character(Unicode.Scalar(UInt32(codePoint))!))
        }
        return table
    }()
}
