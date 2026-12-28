import Foundation

// Shared by the isolated Metal helper and Studio. Errors are in matching pixels
// (longest side at most 1,600), support counts only triangulated observations.
struct GossamerCameraReport: Codable {
    static let minimumAutomaticPhotos = 16

    let input: Int
    let registered: Int
    let points: Int
    let medianError: Double
    let minSupport: Int
    let medianSupport: Int
    let missing: [String]

    func rejection(imageCount: Int, minimum: Int) -> String? {
        guard input == imageCount, registered <= input, missing.count == input - registered else {
            return "Inconsistent photo counts"
        }
        // A strict 95% ceiling requires every camera below 20 photos.
        // Allow one outlier from 16 onwards. Smaller manual solves still
        // need all views, and an explicit coverage floor always wins.
        let allowedMissing = imageCount >= Self.minimumAutomaticPhotos ? max(1, imageCount / 20) : 0
        let required = max(3, minimum, imageCount - allowedMissing)
        guard registered >= required else { return "Registered \(registered) of \(imageCount) photos, need \(required)" }
        guard points >= 100, minSupport >= 30, medianSupport >= max(100, minSupport), medianSupport <= points else {
            return "Weak tracks (\(points) points, minimum support \(minSupport), median \(medianSupport))"
        }
        guard medianError.isFinite, (0...1.5).contains(medianError) else {
            return "Median reprojection error exceeds 1.5 px"
        }
        return nil
    }
}
