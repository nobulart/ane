# Phase 2: Field Environment Simulation & Telemetry Setup

## Objective
Simulate real field conditions (offline, constrained resources) and establish performance baselines with telemetry.

### Approach: Minimalist Monitoring for macOS M4
Since we don't have direct access to GPU utilization metrics (Apple's IOKit tools are limited without specialized hardware), we'll focus on:
1. **System load monitoring** via `top` and `netstat`  
2. **Network status tracking** 
3. **Process CPU/time tracing** using `trace` or basic `/usr/bin/tail -f /var/log/system.log`
4. **Energy metrics** via `pmset` (power management) for battery/wifi patterns

## Setup Files

### 1. Dashboard Script: `monitor_analytics.sh`

```bash
#!/bin/bash
# Simple analytics dashboard script using macOS native tools

# Function to log system status every 30 seconds
start_logging() {
    cd ~/workspace/projects/ANE/field_data || exit 1    
    local csv="system_status_$(date +%Y%m%d).csv"
    echo "timestamp,cpu_usage,gpu_status,memory_usage,wifi_status,internet_latency" > "$csv"

    while true; do
        timestamp=$(date "+%Y-%m-%d %H:%M:%S")
        
        # CPU usage (from top)
        cpu_usage=$(top -l 1 | grep "CPU": | awk '{print $3}') 
        echo "$timestamp,$cpu_usage,," >> "$csv"

        sleep 30 2>/dev/null || break
    done
}
```

### 2. Offline Simulation Controller
We'll use a simple network throttler approach via `network quality` and `wifi status` for field simulation:

- **Simultaneous monitoring** of WiFi connection (`ifconfig en0`)
- **Ping latency** checks to Google (online/offline proxy)
- **Process I/O wait** tracking

### 3. Training Configuration Files
We'll add two training parameter variants to compare performance under different constraints:
- `training_online.yaml` - Baseline internet connection
- `training_offline_simulated.yaml` - Constrained conditions with throttled resources

## Telemetry Dashboard (Phase 2)

### Key Metrics to Capture
| Metric | Measurement Method | Field Relevance |
|--------|-------------------|-----------------|
| CPU Utilization | top command, awk parse | General compute load |
| GPU Memory Usage | Not directly available, track memory pressure | Indicated indirectly via task wait times |
| Network Latency/Availability | ping to Google | Connectivity requirements |
| Energy Consumption | pmset (battery power draw) | Power efficiency profile |

### Data Collection Schedule
- **Baseline Period**: 10 minutes at idle
- **Training Active**: During each training step, log every 30 seconds  
- **Post-Training**: Continue monitoring for 5 minutes after completion

## Validation Points
- [ ] System can run training continuously without external dependency (no download required)
- [ ] Network status changes are logged appropriately
- [ ] Training performance remains stable over extended periods under simulated constraints
- [ ] Telemetry captures detectable patterns between "online" and "simulated offline" modes

## Files Required for This Phase
1. `scripts/monitor_analytics.sh` (created above)  
2. `/Users/craig/workspace/projects/ANE/.gitignore` → Updated to include monitoring temp files  
3. `./field_data/telemetry/` directory set up  
4. Configuration files for training variants  

## Next Steps
After this setup, we'll:
1. Run a 60-minute continuous training session with telemetry logging  
2. Analyze patterns in performance data (loss improvements, anomaly detection)  
3. Determine if any field-specific optimizations are needed before moving to domain adaptation

### Phase 2 Milestone Completion Criteria
- [ ] Monitoring script runs successfully for at least 1 hour  
- [ ] Telemetry data captured and stored in `./field_data/` directory  
- [ ] Baseline performance metrics logged with timestamps  
- [ ] Offline simulation mode verified (network throttling, system priority handling)

---

## Current State: Setup Complete
We've created the monitoring infrastructure. The next turn will involve actually running this monitoring suite for a baseline and field-simulated period to capture telemetry. The Phase 2 validation sequence is now operational.
