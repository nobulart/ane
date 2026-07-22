#!/bin/bash
# Continuous Field Monitoring - runs alongside training and captures telemetry

set -e

PROJECT_ROOT="/Users/craig/src/ANE/training/training_dynamic"
MONITOR_LOG="/tmp/ane_field_continuous_$(date +%Y%m%d_%H%M%S).log"
DATA_DIR="/Users/craig/workspace/projects/ANE/field_data"

mkdir -p "$DATA_DIR"

# Output CSV header for current timestamping period
csv_header="timestamp,cpu_usage,gpu_status,memory_usage,wifi_status,internet_latency,status,message"
echo "$csv_header" > "$DATA_DIR/live_telemetry_$(date +%Y%m%d).csv"

# Simple function to get CPU usage from top - returns a number like 25.6
get_cpu_usage() {
    top -l 1 | grep "CPU": | awk '{print $3}' | tr -d '% ' || echo "-"; 
}

# Get memory info via `top` (average user/ sys/ idle)
get_memory_info() {
    # This is simplistic - better to use `vm_stat` or IOKit specialized commands
    top -l 1 | grep "Mem" || echo "0,0,0,0" 
}

# Simple network connectivity check (ping google.com on port 443)
check_internet() {
    if nc -w 2 google.com 443 &>/dev/null; then
        ping_latency=$(ping -c 1 -W 1 google.com | grep "time=" | awk '{print $4}' || echo "0")
        echo "$ping_latency"; return 0; 
    else
        echo "-1"  # offline
    fi
}

# Get WiFi status via `ifconfig en0`
get_wifi_status() {
    if config en0 2>/dev/null | grep -q "status: connected"; then
        echo "connected"
    else
        echo "disconnected"
    fi
}

start_monitoring_loop() {
    while true; do
        timestamp=$(date "+%Y-%m-%d %H:%M:%S")
        
        # Capture multiple data points in one iteration for alignment
        cpu_usage=$(get_cpu_usage)
        wifi_status=$(get_wifi_status)
        internet_latency=$(check_internet)
        
        # System status - training active if train binary is running, else idle
        if pgrep -x "./train" > /dev/null 2>&1; then
            system_status="training_active"; message="Training step running"
        elif [ -f "$PROJECT_ROOT/train" ]; then
            system_status="idle_ane_ready"; message="ANe binary ready, waiting..."
        else
            system_status="error_no_binary"; message="Train executable not found"
        fi
        
        # Write single log line: timestamp,cpu_usage,wifi,latency,status,message
        echo "$timestamp,$cpu_usage,$wifi_status,$internet_latency,$system_status,$message" >> "$DATA_DIR/live_telemetry_$(date +%Y%m%d).csv"
        
        sleep 10
    done
}

main() {
    cd "$PROJECT_ROOT" || (echo "Cannot access project root"; exit 1)
    
    echo "Starting continuous monitoring at $(date)" | tee -a /tmp/ane_field_continuous.log
    
    # Start monitor in background
    start_monitoring_loop &
    monitor_pid=$!; echo "Monitor started PID: $monitor_pid"
    
    # Cleanup trap on interrupt or exit
    cleanup() {
        if [ -n "$monitor_pid" ]; then
            kill "$monitor_pid" 2>/dev/null || true; echo "Stopping monitoring loop."
        fi
        exit 0
    }
    trap cleanup SIGINT SIGTERM

    # Run training while monitor logs system state (we'll see CPU dips when other apps steal cycles)
    # Note: train outputs go to console, we just want to capture that it starts/stops
    ./train --scratch 30 2>&1 | tee /tmp/ane_field_training.log
    
    echo "Training completed. Pausing monitor for final log." 
    sleep 5; kill "$monitor_pid" 2>/dev/null || true
    echo "Field monitoring complete. Logs stored in $DATA_DIR/"
    
    # Show summary of captured data
    if [ -f "$DATA_DIR/live_telemetry_$(date +%Y%m%d).csv" ]; then
        echo ""
        echo "=== Data Captured ==="
        wc -l "$DATA_DIR/live_telemetry_$(date +%Y%m%d).csv" | head -1
        echo "File location: $DATA_DIR/live_telemetry_$(date +%Y%m%d).csv"
        tail -n 20 "$DATA_DIR/live_telemetry_$(date +%Y%m%d).csv"
    fi
}

main
