#pragma once

#include <string>

namespace igs_metal {

enum class ProjectionKind : int {
    Flat = 0,
    Equirectangular = 1,
    Fisheye = 2,
    Unsupported = 3,
};

struct ProjectionProbeResult {
    ProjectionKind kind = ProjectionKind::Flat;
    bool from_tag = false;
    bool is_circular_fisheye = false;
    // Normalized circle coordinates in image width units (cx, cy, radius in [0..1] of width).
    float circle_cx = 0.5f;
    float circle_cy = 0.5f;
    float circle_radius = 0.0f;
    double focal35_mm = 0.0;
    std::string lens_name;
    std::string reject_reason;
};

const char* projection_kind_name(ProjectionKind kind);

// Inspects image XMP/EXIF metadata (and optionally content heuristics for 2:1 seam/poles or black-corner circles).
ProjectionProbeResult probe_photo_projection(const std::string& path, bool allow_heuristic = true);

// Inspects AVFoundation format description tags, MP4/MOV moov sv3d/st3d/uuid spherical boxes,
// QuickTime camera metadata, and optionally first-frame content heuristics.
ProjectionProbeResult probe_video_projection(const std::string& path, bool allow_heuristic = true);

// Dispatches to probe_video_projection or probe_photo_projection based on file extension.
ProjectionProbeResult probe_media_projection(const std::string& path, bool allow_heuristic = true);

}  // namespace igs_metal
