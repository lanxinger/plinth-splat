import Foundation

/// Extra work must fit alongside the photo cache, Vision and other unified-memory users.
struct PlinthCameraMemory {
    let physical: UInt64
    let available: UInt64
    let processors: Int

    static var current: Self {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.stride)
        let status = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        // Same conservative estimate as the photo staging helper. Free includes speculative pages.
        let pages = UInt64(stats.free_count) + UInt64(min(stats.inactive_count, stats.external_page_count))
        let info = ProcessInfo.processInfo
        return Self(physical: info.physicalMemory, available: status == KERN_SUCCESS ? pages * UInt64(getpagesize()) : 0,
                    processors: info.activeProcessorCount)
    }

    // Each digest reads one MiB at a time. Leave room for the staging
    // helper and any remaining camera or mask buffers in the same process.
    var canVerifyDuringStaging: Bool {
        processors >= 4 && available >= 512 << 20
    }

    var signatureWorkers: Int {
        guard processors >= 4, available >= 256 << 20 else { return 1 }
        return min(4, processors / 2)
    }

    func canPrefetch(width: Int, height: Int) -> Bool {
        // At most one extra oriented photo plus decoder and conversion scratch.
        guard processors >= 4, available >= 512 << 20,
              (1...8192).contains(width), (1...8192).contains(height) else { return false }
        let bytes = UInt64(width * height * 16) + (32 << 20)
        return bytes <= min(physical / 16, available / 4)
    }
}
