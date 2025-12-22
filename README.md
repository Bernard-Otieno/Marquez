# OpenLineage Auto-Capture for Pandas

A comprehensive Python library for automatic data lineage tracking and observability in pandas-based data pipelines using OpenLineage standards.

## Overview

This library provides seamless integration with OpenLineage to automatically capture and emit data lineage metadata from pandas DataFrame operations. It enables data teams to track data flow, transformations, quality metrics, and dependencies across their data pipelines without manual instrumentation.

## Key Features

### 🔄 Automatic Lineage Capture
- **Decorator-based tracking**: Simple `@capture_lineage` decorator for automatic metadata emission
- **Pipeline orchestration**: Context managers for tracking multi-step pipelines with parent-child relationships
- **Multiple DataFrame support**: Emit lineage for multiple DataFrames in a single job execution

### 📊 Column-Level Lineage
- **Column transformation tracking**: Capture how columns flow and transform through your pipeline
- **Auto-detection**: Automatic detection of column mappings from pandas operations
- **Manual mapping**: Explicit column lineage specification for complex transformations
- **Transformation types**: Support for DIRECT, IDENTITY, and custom transformation classifications

### 🎯 Data Quality Integration
- **Quality metrics**: Automatic calculation of row counts, null rates, distinct values, and statistical measures
- **Assertions**: Built-in data quality checks with configurable thresholds
- **Column-level statistics**: Detailed metrics for each column including min/max, mean, standard deviation

### 💾 SQL Query Tracking
- **Query capture**: Track SQL queries executed within pipeline context
- **Multi-dialect support**: Support for PostgreSQL, MySQL, and generic SQL
- **Execution metrics**: Optional execution time tracking
- **Context management**: Automatic query aggregation and cleanup

### 🏷️ Rich Metadata Support
- **Tags**: Job and dataset-level tagging for organization and discovery
- **Ownership**: Track data owners and responsible teams
- **Documentation**: Inline documentation and descriptions
- **Source code location**: Git repository, branch, and version tracking
- **Custom facets**: Extensible facet system for additional metadata

### 🔍 Advanced Features
- **Nested pipelines**: Support for hierarchical pipeline structures
- **Internal dataset detection**: Automatic identification of intermediate datasets
- **Nominal time tracking**: Business time vs execution time separation
- **Processing engine metadata**: Capture environment and runtime information
- **Flexible configuration**: Per-call or global configuration options

## Use Cases

- **Data Pipeline Observability**: Track data flow across ETL/ELT processes
- **Compliance & Auditing**: Maintain audit trails for regulatory requirements
- **Impact Analysis**: Understand downstream dependencies before making changes
- **Data Quality Monitoring**: Continuous monitoring of data quality metrics
- **Root Cause Analysis**: Trace data issues back to their source
- **Documentation**: Auto-generate data lineage documentation

## Architecture

The library is built around several core components:

- **AutoLineageEmitter**: Main class for emitting OpenLineage events
- **PipelineContext**: Manages pipeline state and hierarchical relationships
- **ColumnLineageTracker**: Tracks column-level transformations
- **SQLContext**: Captures and aggregates SQL queries
- **Decorators**: Provide simple APIs for common use cases

## Integration

Works seamlessly with:
- OpenLineage-compatible backends (Marquez, Egeria, etc.)
- Pandas DataFrames
- Python data pipelines
- Jupyter notebooks
- Apache Airflow (via OpenLineage integration)

## Technical Highlights

- **Zero-configuration defaults**: Works out of the box with sensible defaults
- **Minimal performance overhead**: Lightweight metadata capture
- **Type-safe**: Full typing support for better IDE integration
- **Error handling**: Graceful degradation with comprehensive fallback mechanisms
- **Extensible**: Easy to extend with custom facets and transformations
- **Standards-compliant**: Full OpenLineage specification compliance

---

Built with ❤️ for data engineers who value transparency and traceability in their data pipelines.
