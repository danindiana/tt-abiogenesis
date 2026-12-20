#pragma once
// ============================================================================
// tt-abiogenesis — Lock-Free Tenstorrent Sysfs / HWMON / PCIe AER Telemetry
// Safe on hosts with 0, 1, or 2+ Tenstorrent ASICs (zero tt-smi contention)
// ============================================================================

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace abio {

struct TTCardTelemetry {
    int         dev_id     = -1;
    std::string board_type = "Unknown";
    std::string pci_bdf;
    double      temp_c     = 0.0;
    double      power_w    = 0.0;
    double      aiclk_mhz  = 0.0;
    double      voltage_v  = 0.0;
    double      current_a  = 0.0;
    uint64_t    aer_total  = 0;
    bool        present    = false;
};

namespace telemetry_detail {

inline std::string read_line(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    return s;
}

inline double read_num(const std::string& path) {
    auto s = read_line(path);
    if (s.empty()) return 0.0;
    try { return std::stod(s); } catch (...) { return 0.0; }
}

inline uint64_t sum_aer(const std::string& path) {
    std::ifstream f(path);
    if (!f) return 0;
    uint64_t total = 0;
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find_last_of(' ');
        if (pos != std::string::npos) {
            try { total += std::stoull(line.substr(pos + 1)); } catch (...) {}
        }
    }
    return total;
}

} // namespace telemetry_detail

inline TTCardTelemetry read_tt_card_telemetry(int dev_id) {
    TTCardTelemetry t;
    t.dev_id = dev_id;
    std::string base = "/sys/class/tenstorrent/tenstorrent!" + std::to_string(dev_id);
    std::error_code ec;
    if (!std::filesystem::exists(base, ec)) return t;
    t.present = true;

    t.aiclk_mhz = telemetry_detail::read_num(base + "/tt_aiclk");
    std::string subsys = telemetry_detail::read_line(base + "/device/subsystem_device");
    if (subsys == "0x0003") t.board_type = "Grayskull e150 (108c)";
    else if (subsys == "0x0007") t.board_type = "Grayskull e75 (88c)";
    else if (subsys == "0x000a" || subsys == "0x000b") t.board_type = "Wormhole";
    else t.board_type = "Tenstorrent (" + subsys + ")";

    auto dev_link = std::filesystem::canonical(base + "/device", ec);
    if (!ec) {
        t.pci_bdf = dev_link.filename().string();
        std::string pci_path = dev_link.string();
        t.aer_total = telemetry_detail::sum_aer(pci_path + "/aer_dev_correctable")
                    + telemetry_detail::sum_aer(pci_path + "/aer_dev_nonfatal")
                    + telemetry_detail::sum_aer(pci_path + "/aer_dev_fatal");
    }

    std::string hwmon_dir = base + "/device/hwmon";
    if (std::filesystem::exists(hwmon_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(hwmon_dir, ec)) {
            std::string hp = entry.path().string();
            double tm = telemetry_detail::read_num(hp + "/temp1_input");
            double pw = telemetry_detail::read_num(hp + "/power1_input");
            double vv = telemetry_detail::read_num(hp + "/in0_input");
            double ia = telemetry_detail::read_num(hp + "/curr1_input");
            if (tm > 0.0) t.temp_c    = tm / 1000.0;
            if (pw > 0.0) t.power_w   = pw / 1e6;
            if (vv > 0.0) t.voltage_v = vv / 1000.0;
            if (ia > 0.0) t.current_a = ia / 1000.0;
            break;
        }
    }
    return t;
}

inline std::vector<TTCardTelemetry> discover_tt_cards() {
    std::vector<TTCardTelemetry> cards;
    for (int id = 0; id < 8; ++id) {
        auto c = read_tt_card_telemetry(id);
        if (c.present) cards.push_back(std::move(c));
    }
    return cards;
}

} // namespace abio
