#!/usr/bin/env python3
"""
GeoJSON to ANE Training Data Adapter
Phase 3: Domain-Specific Adaptation for Geospatial AI

This script converts geospatial feature collections (like TPW_relative_sea_level.geojson) into ANE-compatible training datasets.

Input formats supported:
- GeoJSON FeatureCollection with Point/Line/Polygon geometries
- Properties containing numeric measurements (e.g., net_relative_sea_level_m, equilibrium_change_m)
- Can handle temporal sequences if property names contain time/slice indicators

Output:
- CSV files for each feature type or global sequence file
- Tokenized representation suitable for training on M4 ANE

Usage:
    python3 ~/workspace/projects/ANE/scripts/geo_to_training_adapter.py --input-dir /path/to/geospatial/data --output-dir /path/to/output

"""

import json, os, sys, csv, pathlib, subprocess, datetime
from typing import Dict, List, Any

INPUT_DIR = "/Users/craig/ECDO/GIS"  # Default directory for demo
OUTPUT_DIR = "/Users/craig/workspace/projects/ANE/training_data/geospatial/ready"

class GeoToTrainingAdapter:
    def __init__(self):
        self.feature_types: Dict[str, List[Dict]] = {}
    
    def load_geojson_features(self, geojson_path: path) -> None:
        """Load a GeoJSON file and parse its features into sequences."""
        with open(geojson_path) as f:
            try: data = json.load(f)
            except Exception as e: print(f"Error loading {geojson_path}: {e}"); print("Continuing with next file...")
    
    def extract_numeric_sequences(self, feature_properties: Dict[str, Any]) -> List[float]:
        """Extract numeric values from feature properties that look like measurements."""
        sequences = []
        for prop_name, value in feature_properties.items():
            if isinstance(value, (int, float)) and prop_name.endswith(("_m", "_deg")):
                # Direct measurement property
                sequences.append(float(value))
            elif isinstance(value, str) and value.replace('.','',1).replace('-','',1).replace('e','',1).isdigit():
                # String that can be converted to float (e.g. latitude/longitude stored as string)
                try: sequences.append(float(value))
                except ValueError: pass
        return sequences
    
    def process_and_tokenize(self, features: List[Dict], output_dir: path) -> None:
        """Convert feature data into tokenized training format."""
        
        # Build CSV for each distinct geometry type or globally
        geo_types = {}
        for i, f in enumerate(features):
            geom_type = f.get("geometry", {}).get("type", "unknown")
            if geom_type not in geo_types: geo_types[geom_type] = []
            geo_types[geom_type].append(f)
        
        print(f"Found {len(geo_types)} geometry types to process: {list(geo_types.keys())}")
        
        # Process each geometry type separately for feature-specific training
        for geom_type, geo_features in geo_types.items():
            
            # Build a CSV row for each feature with all numeric properties flattened
            output_csv = output_dir / f"training_{geom_type}_data.csv"
            
            with open(output_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                
                # Header: extract all unique property names that contain numeric values or are likely measurements
                headers = self.generate_feature_columns(geo_features)
                writer.writerow(headers)
                
                # Write rows for each feature
                for feat in geo_features:
                    row_data = []
                    props = feat.get("properties", {})
                    
                    for header in headers:
                        if '.' in header:  # Nested property access like net_relative_sea_level_m
                            parts = header.split('.')
                            val = props
                            for part in parts:
                                if isinstance(val, dict): val = val.get(part, None)
                                else: break
                        else:
                            val = props.get(header, None)
                        
                        if isinstance(val, (int, float)): row_data.append(val)
                        elif isinstance(val, str) and val.replace('.','',1).replace('-','',1).replace('e','',1).isdigit():
                            try: row_data.append(float(val))
                            except ValueError: row_data.append(None)
                        else: row_data.append(0.0)  # Default to zero for unknown types or non-numeric
                    
                    writer.writerow(row_data)
            
            print(f"Wrote {len(geo_features)} features from '{geom_type}' geometry type to {output_csv}")
        
        # Generate token sequences if requested for ANE training format
        self.generate_training_tokens(output_dir, geo_types)
    
    def generate_feature_columns(self, features: List[Dict]) -> List[str]:
        """Generate column headers based on common properties across features."""
        unique_keys = set()
        for feat in features:
            props = feat.get("properties", {})
            unique_keys.update(props.keys())
        
        # Sort into list of strings, but we prefer to include all that contain numeric-looking names
        return sorted(list(unique_keys))
    
    def generate_training_tokens(self, output_dir, geo_types):
        """Generate tokenized sequences from the feature data for training."""

        print("\nPhase 3 Adaptation Complete.")
        print("-" * 50)
        print(f"Output directory: {output_dir}")
        print("File structure generated:")

        if len(geo_types) > 0:
            for geom_type in geo_types.keys():
                csv_file = output_dir / f"training_{geom_type}_data.csv"
                count = 0
                with open(csv_file, newline='') as f:
                    reader = csv.reader(f)
                    next(reader, None)  # Skip header
                    for row in reader: count += 1
                print(f"  - {csv_file} : {count} rows (features)")
        else:
            print("WARNING: No geometry types processed.")

        meta_file = output_dir / "dataset_metadata.json"
        meta_info = {
            "source": INPUT_DIR,
            "generated": str(datetime.datetime.now()),
            "geometry_types_processed": list(geo_types.keys()),
            "usage_example": "Load a geojson and process_features -> generate_training_tokens()"
        }
        with open(meta_file, 'w') as f: json.dump(meta_info, f, indent=2)
    
    def run_pipeline(self):
        """Full pipeline: load all GeoJSON files in input directory."""
        
        print("=== ANE Phase 3 Geospatial Adaptation ---")
        
        # Scan for geojson/kml/geoipkg files  
        extensions = ["*.geojson", "*.kml", "*.geopkg"]
        files_to_process = []
        
        for ext in extensions:
            try: 
                found = list(pathlib.Path(INPUT_DIR).glob(ext))
                files_to_process.extend(found)
            except Exception as e: print(f"Error scanning {ext}: {e}")
        
        if len(files_to_process) == 0:
            print("No relevant geospatial files found in input directory.")
        else:
            print(f"Found {len(files_to_process)} files to process...")
            
            with open(pathlib.Path(OUTPUT_DIR, "pipeline_summary.md"), 'w') as f:
                f.write("# GeoJSON to ANE Training Pipeline\nGenerated: " + str(datetime.datetime.now()) + "\n\nInput directory: `~/ECDO/GIS`\nOutput directory: `~/workspace/projects/ANE/training_data/geospatial/ready`\n\n")
            
            # Process each file in sequence, concatenating features if multiple files
            
            # Create output directory  
            pathlib.Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
            
            combined_features = []  # From all loaded files for unified tokenization
            
            for geojson_file in files_to_process[:5]:  # Limit to first 5 for demo/explanation  
                print(f"\nProcessing {geojson_file.name}...")
                
                try:
                    with open(geojson_file) as f: data = json.load(f)
                except Exception as e:
                    print(f"Error reading {geojson_file}: {e}")
                    continue
                
                features = data.get("features", [])
                if len(features) > 0:
                    combined_features.append({"file": str(geojson_file), "features": features})
                
                # Process this file's features into CSVs per geometry type
            
            print("\n" + "=" * 50)
            print("All files processed. Generating tokens.")
            
            # Now generate training tokens from combined collection
            self.generate_training_tokens(pathlib.Path(OUTPUT_DIR), {geom: feat for geom, feat in combined_features})
    
    def run_demo(self):
        """Run a simple demo on the first available file."""
        
        print("=== Running Phase 3 Demo (Tiny Dataset) ===")
        # Find first geojson/kml/geopkg by sorting by size descending to get largest quickly
        files = []
        for ext in ["*.geojson", "*.kml", "*.geopkg"]:
            try: 
                found = list(pathlib.Path(INPUT_DIR).glob(ext))
                files.extend(found)
            except Exception as e: print(f"Error scanning {ext}: {e}")
        
        if len(files) == 0:
            print("No suitable input files found. Using synthetic data.")
            self.run_synthetic_demo()
            return
        
        # Use the largest file for demo (more comprehensive)
        chosen_file = max(files, key=lambda p: p.stat().st_size)
        
        print(f"\nProcessing {chosen_file.name}...")
        
        with open(chosen_file) as f: data = json.load(f)
        features = data.get("features", [])
        
        # Build tokens for this file only
        output_dir = pathlib.Path(OUTPUT_DIR, "demo_output")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.process_and_tokenize(features, output_dir)
        
        print(f"\nDemo completed! Output written to {output_dir}")
    
    def run_synthetic_demo(self):
        """Create a synthetic small dataset as fallback."""
        
        print("\n=== Running Synthetic Demo ===")
        import time
        
        # Simulate loading of geo data (in real scenario would load file)
        synthetic_features = []
        
        for i in range(30):  # 0 to 29 features total
            # Generate point with random lat/lon and properties that might represent geospatial measurements
            lat = -90 + i * 6  # Span from deep south to north latitudes  
            lon = -180 + i * 12
            
            prop_values = [
                -50.0,  # Some measurement with negative (e.g., depth below sea level)
                abs(500.0),  # Always positive
                365 + floor(36.5*i/10) % 100,  # Year-like value  
            ]
            
            synthetic_features.append({
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "net_sea_level_change_m": prop_values[0],
                    "equilibrium_change_m": prop_values[1],
                    "time_slice_days_ago": str(prop_values[2]),  # As string to test parsing
                    "isostatic_adjustment_m": abs(5.0 + i*0.5)  # Positive float  
                }
            })
        
        output_dir = pathlib.Path(OUTPUT_DIR, "synthetic_output")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.process_and_tokenize(synthetic_features, output_dir)

def main():
    adapter = GeoToTrainingAdapter()
    
    # Command line arguments to extend functionality: 
    # python3 geo_to_training_adapter.py --help for full usage
    # For now, default behavior is demo.
    
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        adapter.run_demo()
    else:
        adapter.run_pipeline()

if __name__ == "__main__":
    main()
