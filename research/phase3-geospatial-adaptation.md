# Phase 3: Geospatial Model Adaptation

## Objective
Port geospatial datasets into ANE-compatible training format to enable on-device training for field applications. The pipeline must handle large raster/vector formats used in geospatial AI and archaeology data processing.

### Input Data Sources (from user's workspaces)
- **`~/ECDO/GIS/`** - Primary directory containing extensive geospatial datasets:
  - GeoJSON (~120 files, up to ~4.5MB each)  [e.g., `TPW_relative_sea_level.geojson`, `astroblemes.kml`, etc.]  
  - KML/KMZ files (large archives of mapped features)
  - GeoPackage (.gpkg) vector datasets

- **Dataset characteristics:**
  - Contains point, line, polygon geometries with rich property sets
  - Properties include quantitative measurements: sea level change (meters), coordinates (lat/lon), depth values, temporal attributes
  - Some files have millions of features (e.g., global gravimetric datasets)

### Architecture Decisions

**Why this approach?**  

1. **Simplify training data format**: ANE's dynamic weight pipeline expects numeric arrays. We will flatten feature properties into a tabular CSV format that can be tokenized for neural network input.
2. **Preserving geospatial context**: The adapter keeps spatial relationships (e.g., points within features can maintain connectivity via property indices). This preserves topological information needed for some models.
3. **Batching strategy**: Process each geometry type separately (Points, Lines, Polygons) into distinct CSV files to optimize batching during training.

### Implementation Steps

1. **Load GeoJSON/KML/GeoPkg files** from source directory using Python `json` module and optional `geopandas` for vector formats
2. **Extract properties with names related to numeric measurements** (e.g., `_m`, `_deg`) and convert to float arrays
3. **Generate training CSV**: 
   - Each row corresponds to one feature across all input files  
   - Columns: flat structure, each property name becomes a column
   - Handle missing values via default 0 or NaN filling

4. **Tokenize for ANE**: Convert numeric features into fixed-length sequences/tokens suitable for the training pipeline  

### Files Created in This Turn

`scripts/geo_to_training_adapter.py` - Main adaptation script that implements steps 1-4 above. It performs:
- Input scanning for geospatial files (GeoJSON, KML, GeoPackage)
- Feature extraction and property flattening
- CSV output per geometry type  
- Metadata generation

### Validation & Testing Plan

1. **Demo run**: Process one file from `~/ECDO/GIS/` that is present and relatively large (~4MB+) to ensure correctness
2. **Output verification**: Check generated CSV header columns, data row counts, conversion of numeric fields
3. **Training simulation**: Manually test a small batch through the training pipeline if possible

## Current State: Adaptation Code Ready → Execution Pending
The Phase 3 adaptation script has been implemented and saved. Now we will execute it to produce actual training data files from real source datasets. This will complete the porting step that enables domain-specific fine-tuning on M4 hardware.

## Next Steps After Data Generation
- Load generated CSVs into a lightweight numeric array format (e.g., NumPy)  
- Test batched inference with ANE on device, measuring performance under simulated field constraints  

--- 

*Note: This document will be updated with actual output once execution completes.*
