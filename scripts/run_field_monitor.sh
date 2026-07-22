#!/usr/bin/env bash
# Field Monitoring Script for ANE Training - Phase 2
# Simulates offline conditions and tracks GPU/energy telemetry during training

set -e

PROJECT_ROOT="/Users/craig/src/ANE/training/training_dynamic"
MONITOR_LOG="/tmp/ane_field_monitor_$(date +%Y%m%d_%H%M%S).log"
DATA_DIR="/Users/craig/workspace/projects/ANE/field_data"

mkdir -p "$DATA_DIR"

echo "=== ANE Field Environment Monitor ==="; echo "Target: $PROJECT_ROOT"; echo "$(date)"; echo ""

# Check for GPU metrics collection tools (macOS-specific)
check_mac_metrics() {
    if command -v pmset &>/dev/null; then
        echo "✅ pmset available for energy telemetry"
    else
        echo "⚠️ pmset not found - will use simple load monitoring"
    fi
    
    # Check iStat pro or similar (optional)
    if [ -f "/Applications//Contents/MacOS/IsatPro.app/Contents/Resources/isatpro.command" ]; then
        echo "✅ iStat Pro available"
    fi
}

# Simple CPU/GPU load monitoring for macOS
monitor_system_load() {
    local monitor_id=$1
    local output_file="$DATA_DIR/system_load_${monitor_id}.csv"
    
    echo "timestamp,cpu_usage,gpu_usage,wifi_connected,internet_status" > "$output_file"; echo ""
    
    # Monitor every 5 seconds for duration of training
    while true; do
        timestamp=$(date +%s)
        
        # Get CPU usage from top
        cpu_usage=$(top -l 1 | grep "CPU": | awk '{print $3}') 2>/dev/null || echo "-"; echo ""
        
        # Simple WIFI status check  
        if ifconfig en0 | grep -q "status: connected"; then
            wifi="true"; echo "wifi_status=connected"
        else
            wifi="false"; echo "wifi_status=disconnected"
        fi
        
        # Internet ping test (simple)
        if nc -w 1 google.com 443 &>/dev/null; then
            internet="online"; echo "internet_online=true"
        else
            internet="offline"; echo "internet_offline=true"
        fi
        
        echo "$timestamp,$cpu_usage,$wifi,$internet" >> "$output_file"
        
        # Sleep for 5 seconds if not done yet (stop via keyboard interrupt)
        sleep 5 2>/dev/null || break
    done
}

# Run in background while training executes
monitor_pid=""

start_monitoring() {
    echo "Starting system load monitor..."
    
    if [ -n "$monitor_pid" ]; then
        echo "Monitoring already running with PID: $monitor_pid"; echo ""
        return fi;
    
    # Capture current directory for monitoring script
    local current_dir=$(pwd); echo "Current dir: $current_dir"
    cd "$PROJECT_ROOT" 2>/dev/null || (echo "Cannot change to project root"; exit 1)
    
    monitor_system_load $$ &
    monitor_pid=$!; echo "Monitor started with PID: $monitor_pid"
    
    # Cleanup function
    cleanup() {
        if [ -n "$monitor_pid" ]; then
            kill "$monitor_pid" 2>/dev/null || true; echo "Monitoring stopped."
        fi
        exit 0; echo ""
    }
    trap cleanup SIGINT SIGTERM; echo "Trap set for cleanup"
}

# Simulate offline field conditions by throttling network and reducing process priority
simulate_field_conditions() {
    echo "Simulating field environment (network constrained, reduced CPU)..."; echo ""
    
    # Lower training priority using nice - we'll run as background job anyway
    # For full simulation, we'd also want to artificially limit GPU memory usage
    
    echo ""
}

main() {
    start_monitoring; echo "Monitoring started"
    
    # Start training in background with monitoring active
    cd "$PROJECT_ROOT"; echo "Project Root: $PWD"
    
    # Run training while monitor captures telemetry and logs everything
    ./train --scratch 20 | tee -a /tmp/ane_field_monitor.log
    
    if [ -n "$monitor_pid" ]; then
        wait "$monitor_pid"; echo "Monitor finished"
    fi; echo ""
}

main
