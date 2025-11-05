"""
Enhanced Retro OpenLineage Auto-Capture with Pipeline Support + Column Lineage
------------------------------------------------------------------------------
Full patched version with pipeline-level lineage tracking, data quality metrics, and column-level lineage.
"""

from __future__ import annotations
import os
import uuid
import json
import math
import socket
import platform
import datetime as dt
from urllib.parse import urlparse
from dataclasses import dataclass, field
from contextlib import contextmanager
import typing as t
from functools import wraps
import logging
import ast
import inspect
import re

import numpy as np
import pandas as pd
from openlineage.client import OpenLineageClient
from openlineage.client.run import RunEvent, RunState, Run, Job, InputDataset, OutputDataset
from openlineage.client.facet import DocumentationJobFacet, SchemaDatasetFacet, SchemaField, ColumnLineageDatasetFacet
from openlineage.client.transport.http import HttpTransport, HttpConfig
import urllib3

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Column Lineage Data Structures
# ----------------------------------------------------------------------------

@dataclass
class ColumnTransformation:
    """Represents a column transformation in the lineage."""
    source_columns: t.List[str]
    target_column: str
    transformation_type: str
    transformation_description: t.Optional[str] = None
    function_name: t.Optional[str] = None


@dataclass
class ColumnLineageMapping:
    """Maps column lineage for a dataset transformation."""
    source_dataset: str
    target_dataset: str
    transformations: t.List[ColumnTransformation] = field(default_factory=list)
    
    def add_transformation(self, source_cols: t.List[str], target_col: str, 
                          transformation_type: str, description: str = None):
        """Add a column transformation to the mapping."""
        self.transformations.append(
            ColumnTransformation(
                source_columns=source_cols,
                target_column=target_col,
                transformation_type=transformation_type,
                transformation_description=description
            )
        )


class ColumnLineageTracker:
    """Tracks column-level transformations for lineage emission."""
    
    def __init__(self):
        self.mappings: t.Dict[str, ColumnLineageMapping] = {}
        self.current_mapping: t.Optional[ColumnLineageMapping] = None
    
    def start_transformation(self, source_dataset: str, target_dataset: str):
        """Start tracking a new transformation."""
        mapping = ColumnLineageMapping(source_dataset, target_dataset)
        self.mappings[target_dataset] = mapping
        self.current_mapping = mapping
        return mapping
    
    def add_column_mapping(self, source_cols: t.List[str], target_col: str, 
                          transformation_type: str, description: str = None):
        """Add a column mapping to the current transformation."""
        if self.current_mapping:
            self.current_mapping.add_transformation(
                source_cols, target_col, transformation_type, description
            )
    
    def get_mapping(self, dataset_name: str) -> t.Optional[ColumnLineageMapping]:
        """Get column lineage mapping for a dataset."""
        return self.mappings.get(dataset_name)
    
    def clear_mapping(self, dataset_name: str):
        """Clear mapping for a dataset."""
        if dataset_name in self.mappings:
            del self.mappings[dataset_name]


# ----------------------------------------------------------------------------
# Pipeline State Management
# ----------------------------------------------------------------------------

@dataclass
class PipelineRun:
    pipeline_id: str
    pipeline_name: str
    parent_run_id: str
    namespace: str
    created_datasets: t.Set[str] = field(default_factory=set)
    consumed_datasets: t.Set[str] = field(default_factory=set)
    step_runs: t.List[str] = field(default_factory=list)
    start_time: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))
    metadata: t.Dict[str, t.Any] = field(default_factory=dict)


class PipelineContext:
    def __init__(self, namespace="default"):
        self._current_pipeline: t.Optional[PipelineRun] = None
        self._pipeline_stack: t.List[PipelineRun] = []
        self.namespace = namespace

    def start_pipeline(self, pipeline_name: str, namespace: str = "ml-pipeline", metadata: t.Dict = None) -> str:
        pipeline_id = str(uuid.uuid4())
        parent_run_id = str(uuid.uuid4())
        pipeline_run = PipelineRun(
            pipeline_id=pipeline_id,
            pipeline_name=pipeline_name,
            parent_run_id=parent_run_id,
            namespace=namespace,
            metadata=metadata or {}
        )
        if self._current_pipeline:
            self._pipeline_stack.append(self._current_pipeline)
        self._current_pipeline = pipeline_run
        return pipeline_id

    def end_pipeline(self) -> t.Optional[PipelineRun]:
        finished_pipeline = self._current_pipeline
        if self._pipeline_stack:
            self._current_pipeline = self._pipeline_stack.pop()
        else:
            self._current_pipeline = None
        return finished_pipeline

    @property
    def current_pipeline(self) -> t.Optional[PipelineRun]:
        return self._current_pipeline

    def register_dataset_creation(self, dataset_name: str):
        if self._current_pipeline:
            self._current_pipeline.created_datasets.add(dataset_name)

    def register_dataset_consumption(self, dataset_name: str):
        if self._current_pipeline:
            self._current_pipeline.consumed_datasets.add(dataset_name)

    def register_step_run(self, run_id: str):
        if self._current_pipeline:
            self._current_pipeline.step_runs.append(run_id)

    def is_dataset_internal(self, dataset_name: str) -> bool:
        if not self._current_pipeline:
            return False
        return dataset_name in self._current_pipeline.created_datasets


_pipeline_context = PipelineContext()
_column_tracker = ColumnLineageTracker()

# ----------------------------------------------------------------------------
# SQL Query Tracking
# ----------------------------------------------------------------------------

@dataclass
class SQLQuery:
    """Represents a SQL query execution."""
    query: str
    dialect: str = "sql"
    description: t.Optional[str] = None
    timestamp: str = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat())
    execution_time_ms: t.Optional[float] = None


class SQLContext:
    """Global context for tracking SQL queries."""
    
    def __init__(self):
        self.queries: t.List[SQLQuery] = []
        self._enabled = True
    
    def add_query(self, query: str, dialect: str = "sql", description: str = None, execution_time_ms: float = None):
        if self._enabled:
            self.queries.append(SQLQuery(query=query, dialect=dialect, description=description, execution_time_ms=execution_time_ms))
            logger.debug(f"Tracked SQL query: {query[:100]}...")
    
    def clear(self):
        self.queries.clear()
    
    def disable(self):
        self._enabled = False
    
    def enable(self):
        self._enabled = True
    
    @property
    def enabled(self) -> bool:
        return self._enabled

_sql_context = SQLContext()




# ----------------------------------------------------------------------------
# UUID utility
# ----------------------------------------------------------------------------

def generate_new_uuid() -> uuid.UUID:
    return uuid.uuid4()


# ----------------------------------------------------------------------------
# OpenLineage client
# ----------------------------------------------------------------------------

def _build_client() -> OpenLineageClient:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    config = HttpConfig(
        url="https://ml-lineage-api.default-tenant.app.iguazio-dev.safaricom.net",
        endpoint="/api/v1/lineage",
        timeout=5,
        verify=False,
    )
    transport = HttpTransport(config)
    return OpenLineageClient(transport=transport)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _ol_type_from_dtype(dtype: t.Any) -> str:
    """Convert pandas dtype to OpenLineage schema type."""
    if pd.api.types.is_integer_dtype(dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE"
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TIMESTAMP"
    return "VARCHAR"


def _safe_cast_numeric(value):
    """Safely cast value to numeric, handling NaN and inf values."""
    if pd.isna(value) or np.isinf(value):
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _auto_detect_column_lineage(func, source_dataset: str, target_dataset: str) -> t.Optional[ColumnLineageMapping]:
    """
    Attempt to auto-detect column lineage from function source code.
    This is a basic implementation - more sophisticated parsing would be needed for complex cases.
    """
    try:
        source_code = inspect.getsource(func)
        mapping = ColumnLineageMapping(source_dataset, target_dataset)
        
        # Simple regex patterns for common pandas operations
        patterns = {
            r"(\w+)\['(\w+)'\]\s*=\s*(\w+)\['(\w+)'\]": "DIRECT",  # df['new'] = df['old']
            r"(\w+)\['(\w+)'\]\s*=\s*(\w+)\['(\w+)'\]\s*\+\s*(\w+)\['(\w+)'\]": "IDENTITY",  # df['new'] = df['a'] + df['b']
            r"\.rename\(.*'(\w+)':\s*'(\w+)'": "DIRECT",  # df.rename({'old': 'new'})
        }
        
        for pattern, transformation_type in patterns.items():
            matches = re.finditer(pattern, source_code)
            for match in matches:
                groups = match.groups()
                if transformation_type == "DIRECT" and len(groups) >= 4:
                    # Direct mapping: new_col = old_col
                    mapping.add_transformation([groups[3]], groups[1], transformation_type)
                elif transformation_type == "IDENTITY" and len(groups) >= 6:
                    # Combined mapping: new_col = col1 + col2
                    mapping.add_transformation([groups[3], groups[5]], groups[1], transformation_type)
        
        return mapping if mapping.transformations else None
        
    except Exception as e:
        logger.warning(f"Could not auto-detect column lineage for {func.__name__}: {e}")
        return None


# ----------------------------------------------------------------------------
# Main Emitter
# ----------------------------------------------------------------------------

class AutoLineageEmitter:
    def __init__(self, namespace, producer=None, default_owner=None, client=None,
                 default_job_tags: t.Optional[t.List[str]] = None,
                 default_dataset_tags: t.Optional[t.List[str]] = None):
        self.namespace = namespace
        self.producer = producer or "https://github.com/your-org/openlineage-autocapture"
        self.default_owner = default_owner
        self.client = client or _build_client()
        self.column_tracker = _column_tracker
        self.default_job_tags = default_job_tags or []
        self.default_dataset_tags = default_dataset_tags or []

    @contextmanager
    def pipeline(self, pipeline_name: str, namespace: t.Optional[str] = None, metadata: t.Dict = None):
        """Context manager for pipeline-level lineage tracking."""
        effective_namespace = namespace or self.namespace
        pipeline_id = _pipeline_context.start_pipeline(pipeline_name, effective_namespace, metadata)
        try:
            logger.info(f"🚀 Started pipeline: {pipeline_name} (ID: {pipeline_id[:8]}...)")
            yield pipeline_id
        finally:
            finished_pipeline = _pipeline_context.end_pipeline()
            if finished_pipeline:
                self._emit_pipeline_summary(finished_pipeline)
                logger.info(f"✅ Completed pipeline: {pipeline_name}")

    @contextmanager
    def track_column_transformation(self, source_dataset: str, target_dataset: str):
        """Context manager for tracking column transformations."""
        mapping = self.column_tracker.start_transformation(source_dataset, target_dataset)
        try:
            yield mapping
        finally:
            # The mapping is automatically stored in the tracker
            pass

    def emit_for_multiple_dataframes(
        self,
        dfs: t.Dict[str, pd.DataFrame],
        job_name: str,
        description: str,
        input_datasets: t.Optional[t.List[str]] = None,
        owners: t.Optional[t.List[dict]] = None,
        code_repo_url: t.Optional[str] = None,
        code_branch: t.Optional[str] = None,
        code_version: t.Optional[str] = None,
        generate_basic_assertions: bool = True,
        **kwargs
    ) -> t.List[str]:
        """Emit lineage for multiple DataFrames from a single job."""
        run_ids = []
        for dataset_name, df in dfs.items():
            run_id = self.emit_for_dataframe(
                df=df,
                job_name=f"{job_name}_{dataset_name}",
                dataset_name=dataset_name,
                description=f"{description} - {dataset_name}",
                input_datasets=input_datasets,
                owners=owners,
                code_repo_url=code_repo_url,
                code_branch=code_branch,
                code_version=code_version,
                generate_basic_assertions=generate_basic_assertions,
                **kwargs
            )
            run_ids.append(run_id)
        return run_ids

    def emit_for_dataframe(
        self, 
        df: pd.DataFrame, 
        job_name: str, 
        dataset_name: str, 
        description: str, *,
        source_type: t.Optional[str] = None,
        source_uri: t.Optional[str] = None,
        input_datasets: t.Optional[t.List[str]] = None,
        output_uri: t.Optional[str] = None,
        mark_as_output: bool = False,
        skip_as_input: bool = False,
        owners: t.Optional[t.List[dict]] = None,
        code_repo_url: t.Optional[str] = None,
        code_branch: t.Optional[str] = None,
        code_version: t.Optional[str] = None,
        generate_basic_assertions: bool = True,
        null_rate_warn_threshold: float = 0.1,
        null_rate_crit_threshold: float = 0.3,
        nominal_start: t.Optional[dt.datetime] = None,
        nominal_end: t.Optional[dt.datetime] = None,
        column_docs: t.Optional[t.Dict[str, str]] = None,
        # Column lineage parameters
        column_lineage: t.Optional[ColumnLineageMapping] = None,
        auto_detect_column_lineage: bool = False,
        source_dataset_for_lineage: t.Optional[str] = None,
        job_tags: t.Optional[t.List[str]] = None,
        dataset_tags: t.Optional[t.List[str]] = None,
        sql_query: t.Optional[str] = None,
        sql_dialect: str = "sql",
        column_tags: t.Optional[t.Dict[str, t.List[str]]] = None,
        capture_sql_context: bool = True,
        custom_job_facets: t.Optional[t.Dict[str, t.Any]] = None,
        custom_run_facets: t.Optional[t.Dict[str, t.Any]] = None,
        custom_dataset_facets: t.Optional[t.Dict[str, t.Any]] = None,
    ) -> str:
        
        """Emit OpenLineage event for a single DataFrame with optional column lineage."""
        
        run_id = str(generate_new_uuid())
        now = dt.datetime.now(dt.timezone.utc)
        _pipeline_context.register_step_run(run_id)
        current_pipeline = _pipeline_context.current_pipeline
        _pipeline_context.register_dataset_creation(dataset_name)

        if not source_type and source_uri:
            source_type = self._detect_source_type(source_uri)

        parent_run = None
        if current_pipeline:
            parent_run = {
                "runId": current_pipeline.parent_run_id,
                "job": {"namespace": current_pipeline.namespace, "name": current_pipeline.pipeline_name}
            }

        # Job facets - use proper OpenLineage schema URLs
        job_facets: dict = {}
        if description:
            job_facets["documentation"] = {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/DocumentationJobFacet",
                "description": description
            }
        
        owners_list = owners or ([self.default_owner] if self.default_owner else [])
        if owners_list:
            # Ensure owners have proper structure
            formatted_owners = []
            for owner in owners_list:
                if isinstance(owner, dict):
                    # Ensure required fields exist
                    formatted_owner = {"name": owner.get("name", "unknown")}
                    if "email" in owner:
                        formatted_owner["email"] = owner["email"]
                    formatted_owners.append(formatted_owner)
                elif isinstance(owner, str):
                    formatted_owners.append({"name": owner})
                else:
                    formatted_owners.append({"name": str(owner)})
            
            job_facets["ownership"] = {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/OwnershipJobFacet",
                "owners": formatted_owners
            }

        if code_repo_url or code_version or code_branch:
            job_facets["sourceCodeLocation"] = {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/SourceCodeLocationJobFacet",
                "type": "git" if code_repo_url else "notebook",
                "url": code_repo_url,
                "branch": code_branch,
                "version": code_version
            }
            # SQL facet
        sql_queries = []
        if sql_query:
            sql_queries.append({"query": sql_query, "dialect": sql_dialect})
        
        if capture_sql_context and _sql_context.queries:
            sql_queries.extend([{"query": q.query, "dialect": q.dialect} for q in _sql_context.queries])
        
        if sql_queries:
            if len(sql_queries) == 1:
                query_text = sql_queries[0]["query"]
            else:
                query_text = "\n\n-- Multiple queries --\n\n".join(
                    f"-- Query {i+1} ({q['dialect']}) --\n{q['query']}" for i, q in enumerate(sql_queries)
                )
            job_facets["sql"] = {
                "_producer": self.producer,
                "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/SQLJobFacet.json",
                "query": query_text
            }
        
        # Job tags
        all_job_tags = list(set(self.default_job_tags + (job_tags or [])))
        if all_job_tags:
            job_facets["tags"] = {
                "_producer": self.producer,
                "_schemaURL": f"{self.producer}/facets/TagsJobFacet.json",
                "tags": all_job_tags
            }
        
        if custom_job_facets:
            job_facets.update(custom_job_facets)

        job = Job(namespace=self.namespace, name=job_name, facets=job_facets)

        run_facets: dict = {
            "processingEngine": {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/ProcessingEngineRunFacet",
                "name": "python-pandas",
                "version": platform.python_version()
            }
        }

        # Only add environment facet if we have meaningful data
        user = os.getenv("USER") or os.getenv("USERNAME")
        if user and user != "unknown":
            run_facets["environment"] = {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/EnvironmentRunFacet",
                "environment": {
                    "host": socket.gethostname(),
                    "user": user
                }
            }

        start_time = nominal_start if nominal_start else now
        end_time = nominal_end if nominal_end else now

        run_facets["nominalTime"] = {
            "_producer": self.producer,
            "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/NominalTimeRunFacet",
            "nominalStartTime": start_time.isoformat(),
            "nominalEndTime": end_time.isoformat()
        }

        if parent_run:
            run_facets["parent"] = {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/ParentRunFacet",
                **parent_run
            }
        if custom_run_facets:
            run_facets.update(custom_run_facets)    

        run = Run(runId=run_id, facets=run_facets)

        # Schema facet
        schema_fields = [
                SchemaField(
                    name=str(col),
                    type=_ol_type_from_dtype(dtype),
                    description=(column_docs or {}).get(str(col)),
                ) 
                for col, dtype in df.dtypes.items()
            ]
        schema_facet = SchemaDatasetFacet(fields=schema_fields)

        # Inputs
        inputs = []
        if input_datasets:
            for ds in input_datasets:
                inputs.append(
                    InputDataset(
                        namespace=self.namespace,
                        name=ds,
                        facets={
                            "dataSource": {
                                "_producer": self.producer,
                                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/DataSourceDatasetFacet",
                                "name": "internal.pochi",
                                "uri": f"internal://{self.namespace}/{ds}"
                            }
                        }
                    )
                )
                _pipeline_context.register_dataset_consumption(ds)

        # Outputs - simplified facets structure
        output_facets = {
            "schema": schema_facet,
            "dataSource": {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/DataSourceDatasetFacet",
                "name": "internal.pochi",
                "uri": output_uri or f"internal://{self.namespace}/{dataset_name}"
            }
        }

        # Only add quality metrics if explicitly requested and they're simple
        if generate_basic_assertions:
            try:
                quality_metrics = self._build_simple_quality_metrics(df)
                if quality_metrics:
                    output_facets["dataQualityMetrics"] = quality_metrics
                    
                quality_assertions = self._build_basic_assertions(
                    df,
                    warn_threshold=null_rate_warn_threshold,
                    crit_threshold=null_rate_crit_threshold
                )
                if quality_assertions:
                    output_facets["dataQualityAssertions"] = quality_assertions
                    
            except Exception as e:
                logger.warning(f"Skipping quality metrics due to error: {e}")

        # NEW: Add column lineage facet if available
        if column_lineage is None:
            column_lineage = self.column_tracker.get_mapping(dataset_name)

        if column_lineage and column_lineage.transformations:
            try:
                column_lineage_facet = self._build_column_lineage_facet(column_lineage, df)
                if column_lineage_facet:
                    output_facets["columnLineage"] = column_lineage_facet
            except Exception as e:
                logger.warning(f"Failed to build column lineage facet for {dataset_name}: {e}")
        # Dataset tags
        all_dataset_tags = list(set(self.default_dataset_tags + (dataset_tags or [])))
        if all_dataset_tags:
            output_facets["tags"] = {
                "_producer": self.producer,
                "_schemaURL": f"{self.producer}/facets/TagsDatasetFacet.json",
                "tags": all_dataset_tags
            }
        
        if column_tags:
            output_facets["columnTags"] = {
                "_producer": self.producer,
                "_schemaURL": f"{self.producer}/facets/ColumnTagsDatasetFacet.json",
                "tags": column_tags
            }
        
        if custom_dataset_facets:
            output_facets.update(custom_dataset_facets)

        outputs = [OutputDataset(namespace=self.namespace, name=dataset_name, facets=output_facets)]

        # Create proper OpenLineage event
        event = RunEvent(
            eventType=RunState.COMPLETE,  # Use the enum, not string
            eventTime=now.isoformat(),
            run=run,
            job=job,
            inputs=inputs,
            outputs=outputs,
            producer=self.producer,
            schemaURL="https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json"
        )

        try:
            self.client.emit(event)
            
            if column_lineage:
                logger.info(f"✅ Emitted lineage with column lineage for dataset: {dataset_name}")
            else:
                logger.info(f"✅ Emitted lineage for dataset: {dataset_name}")
                
            log_parts = [f"✅ Emitted lineage for dataset: {dataset_name}"]
            if job_tags or self.default_job_tags:
                all_tags = list(set(self.default_job_tags + (job_tags or [])))
                log_parts.append(f"📌 Tags: {', '.join(all_tags)}")
            if sql_query or (capture_sql_context and _sql_context.queries):
                query_count = 1 if sql_query else len(_sql_context.queries)
                log_parts.append(f"📊 SQL: {query_count} queries")
            if column_lineage and column_lineage.transformations:
                log_parts.append(f"🔗 {len(column_lineage.transformations)} column transformations")
            logger.info(" | ".join(log_parts))
            
            if capture_sql_context:
                _sql_context.clear()
            
            
        except Exception as e:
            logger.error(f"❌ Failed to emit lineage for dataset {dataset_name}: {e}")
            
            # If the main client fails, try a minimal event first
            try:
                logger.info("Attempting minimal event emission...")
                self._emit_minimal_event(run_id, job_name, dataset_name, df)
            except Exception as minimal_e:
                logger.error(f"❌ Minimal event emission failed: {minimal_e}")
                
                # If minimal fails, try direct HTTP approach
                try:
                    logger.info("Attempting direct HTTP emission...")
                    self._emit_direct_http(event, column_lineage, dataset_name)
                except Exception as fallback_e:
                    logger.error(f"❌ Fallback HTTP emission also failed: {fallback_e}")
                    # Log the event structure for debugging
                    self._log_event_for_debug(event)
                    raise e  # Raise the original error

        return run_id

    def _detect_source_type(self, uri: str) -> str:
        """Detect source type from URI."""
        if uri.startswith("s3://"):
            return "s3"
        elif uri.startswith("file://") or uri.startswith("/"):
            return "file"
        elif uri.startswith("http"):
            return "http"
        elif "postgres" in uri or "postgresql" in uri:
            return "postgresql"
        elif "mysql" in uri:
            return "mysql"
        else:
            return "unknown"

    def _build_simple_quality_metrics(self, df: pd.DataFrame) -> t.Optional[dict]:
        """Build simplified data quality metrics facet."""
        try:
            # Basic row and column counts
            row_count = len(df)
            column_count = len(df.columns)
            
            # Calculate total data size in bytes
            memory_usage = df.memory_usage(deep=True).sum()
            
            # Column-level statistics
            column_metrics = {}
            for col in df.columns:
                col_data = df[col]
                null_count = int(col_data.isna().sum())
                distinct_count = int(col_data.nunique()) if not col_data.empty else 0
                
                col_metrics[col] = {
                    "nullCount": null_count,
                    "distinctCount": distinct_count,
                    "nullRate": float(null_count / row_count) if row_count > 0 else 0.0
                }
                
                # Add numeric statistics only for numeric columns
                if pd.api.types.is_numeric_dtype(col_data) and not col_data.empty:
                    numeric_data = col_data.dropna()
                    if len(numeric_data) > 0:
                        col_metrics[col].update({
                            "min": _safe_cast_numeric(numeric_data.min()),
                            "max": _safe_cast_numeric(numeric_data.max()),
                            "mean": _safe_cast_numeric(numeric_data.mean()),
                            "stddev": _safe_cast_numeric(numeric_data.std())
                        })
            
            metrics = {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/DataQualityMetricsDatasetFacet",
                "rowCount": row_count,
                "columnCount": column_count,
                "bytes": int(memory_usage),
                "columnMetrics": column_metrics
            }
            return metrics
            
        except Exception as e:
            logger.warning(f"Error building quality metrics: {e}")
            return None

    def _build_basic_assertions(self, df: pd.DataFrame, warn_threshold: float = 0.1, crit_threshold: float = 0.3) -> t.Optional[dict]:
        """Build proper data quality assertions that pass OpenLineage validation."""
        try:
            assertions = []
            row_count = len(df)
            
            # Row count assertion
            assertions.append({
                "assertion": "NOT_NULL",
                "success": row_count > 0,
                "column": "*"
            })
            
            # Column-level assertions
            for col in df.columns:
                null_count = df[col].isna().sum()
                null_rate = float(null_count / row_count) if row_count > 0 else 0.0
                
                # Null rate assertions with proper assertion types
                assertions.append({
                    "assertion": "NOT_NULL", 
                    "success": null_rate <= warn_threshold,
                    "column": col
                })
                
                # Completeness assertion
                assertions.append({
                    "assertion": "COMPLETENESS",
                    "success": null_rate <= crit_threshold,
                    "column": col
                })
                
                # For numeric columns, add range assertions
                if pd.api.types.is_numeric_dtype(df[col]):
                    numeric_data = df[col].dropna()
                    if len(numeric_data) > 0:
                        # Check for reasonable values (no infinite values)
                        has_finite_values = np.isfinite(numeric_data).all()
                        assertions.append({
                            "assertion": "BETWEEN",
                            "success": has_finite_values,
                            "column": col
                        })
            
            return {
                "_producer": self.producer,
                "_schemaURL": "https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json#/definitions/DataQualityAssertionsDatasetFacet",
                "assertions": assertions
            }
            
        except Exception as e:
            logger.warning(f"Error building quality assertions: {e}")
            return None

    def _build_quality_metrics(self, df: pd.DataFrame) -> dict:
        """Build data quality metrics facet."""
        metrics = {
            "_producer": self.producer,
            "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/DataQualityMetricsDatasetFacet.json",
            "rowCount": len(df),
            "size": df.memory_usage(deep=True).sum(),
            "columnCount": len(df.columns)
        }

        # Column-level metrics
        column_metrics = {}
        for col in df.columns:
            col_data = df[col]
            col_metrics = {
                "nullCount": int(col_data.isna().sum()),
                "nullRate": float(col_data.isna().mean()),
                "distinctCount": int(col_data.nunique()) if not col_data.empty else 0
            }

            # Numeric column metrics
            if pd.api.types.is_numeric_dtype(col_data):
                numeric_data = col_data.dropna()
                if not numeric_data.empty:
                    col_metrics.update({
                        "min": _safe_cast_numeric(numeric_data.min()),
                        "max": _safe_cast_numeric(numeric_data.max()),
                        "mean": _safe_cast_numeric(numeric_data.mean()),
                        "median": _safe_cast_numeric(numeric_data.median()),
                        "stddev": _safe_cast_numeric(numeric_data.std())
                    })

            column_metrics[col] = col_metrics

        metrics["columnMetrics"] = column_metrics
        return metrics

    def _build_basic_assertions(self, df: pd.DataFrame, warn_threshold: float = 0.1, crit_threshold: float = 0.3) -> dict:
        """Build basic data quality assertions."""
        assertions = []

        # Row count assertion
        assertions.append({
            "assertion": "rowCount",
            "success": len(df) > 0,
            "column": None
        })

        # Column-level null rate assertions
        for col in df.columns:
            null_rate = df[col].isna().mean()
            
            # Warning threshold
            assertions.append({
                "assertion": f"nullRate_{col}_warn",
                "success": null_rate <= warn_threshold,
                "column": col,
                "value": null_rate,
                "threshold": warn_threshold
            })

            # Critical threshold
            assertions.append({
                "assertion": f"nullRate_{col}_crit",
                "success": null_rate <= crit_threshold,
                "column": col,
                "value": null_rate,
                "threshold": crit_threshold
            })

        return {
            "_producer": self.producer,
            "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/DataQualityAssertionsDatasetFacet.json",
            "assertions": assertions
        }

    def _build_column_lineage_facet(
        self,
        column_lineage: ColumnLineageMapping,
        df: pd.DataFrame
    ) -> t.Optional[dict]:
        """Build the column lineage facet as a dictionary following OpenLineage spec."""
        if not column_lineage.transformations:
            return None
            
        fields_dict = {}
        
        for transformation in column_lineage.transformations:
            if transformation.target_column in df.columns:
                input_fields = []
                for source_col in transformation.source_columns:
                    input_fields.append({
                        "namespace": self.namespace,
                        "name": column_lineage.source_dataset,
                        "field": source_col
                    })
                
                field_lineage = {
                    "inputFields": input_fields
                }
                
                # Only add transformation type if it's not empty
                if transformation.transformation_type:
                    field_lineage["transformationType"] = transformation.transformation_type
                    
                # Only add description if it exists
                if transformation.transformation_description:
                    field_lineage["transformationDescription"] = transformation.transformation_description
                
                fields_dict[transformation.target_column] = field_lineage
        
        if not fields_dict:
            return None
            
        return {
            "_producer": self.producer,
            "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/ColumnLineageDatasetFacet.json",
            "fields": fields_dict
        }

    def _serialize_facets(self, facets: dict) -> dict:
        """Serialize facets to ensure proper JSON serialization."""
        serialized = {}
        for key, facet in facets.items():
            if hasattr(facet, '__dict__'):
                # Handle OpenLineage facet objects
                if hasattr(facet, '_producer'):
                    facet_dict = {
                        "_producer": facet._producer,
                        "_schemaURL": getattr(facet, '_schemaURL', None)
                    }
                    
                    # Handle SchemaDatasetFacet specially
                    if key == 'schema' and hasattr(facet, 'fields'):
                        facet_dict['fields'] = [
                            {
                                "name": field.name,
                                "type": field.type,
                                "description": field.description
                            } for field in facet.fields
                        ]
                    else:
                        # Add other attributes
                        for attr_key, attr_value in facet.__dict__.items():
                            if not attr_key.startswith('_'):
                                facet_dict[attr_key] = attr_value
                    
                    serialized[key] = facet_dict
                else:
                    serialized[key] = facet.__dict__
            elif isinstance(facet, dict):
                serialized[key] = facet
            else:
                serialized[key] = facet
        return serialized

    def _emit_minimal_event(self, run_id: str, job_name: str, dataset_name: str, df: pd.DataFrame):
        """Emit the most minimal OpenLineage event possible."""
        from openlineage.client.run import RunEvent, RunState, Run, Job, OutputDataset
        import datetime as dt
        
        # Absolutely minimal event structure
        minimal_run = Run(runId=run_id)
        minimal_job = Job(namespace=self.namespace, name=job_name)
        
        # Only include basic schema
        schema_fields = [
            SchemaField(name=str(col), type=_ol_type_from_dtype(dtype))
            for col, dtype in df.dtypes.items()
        ]
        schema_facet = SchemaDatasetFacet(fields=schema_fields)
        
        minimal_output = OutputDataset(
            namespace=self.namespace,
            name=dataset_name,
            facets={"schema": schema_facet}
        )
        
        minimal_event = RunEvent(
            eventType=RunState.COMPLETE,
            eventTime=dt.datetime.now(dt.timezone.utc).isoformat(),
            run=minimal_run,
            job=minimal_job,
            inputs=[],
            outputs=[minimal_output],
            producer=self.producer,
            schemaURL="https://raw.githubusercontent.com/OpenLineage/OpenLineage/main/spec/OpenLineage.json"
        )
        
        self.client.emit(minimal_event)
        logger.info(f"✅ Emitted minimal lineage for dataset: {dataset_name}")

    def _emit_direct_http(self, event, column_lineage, dataset_name):
        """Direct HTTP emission as fallback."""
        import requests
        import json
        
        # Build the event dictionary with proper serialization
        event_dict = {
            "eventType": "COMPLETE",  # String for HTTP request
            "eventTime": event.eventTime,
            "run": {
                "runId": event.run.runId,
                "facets": event.run.facets
            },
            "job": {
                "namespace": event.job.namespace,
                "name": event.job.name,
                "facets": event.job.facets
            },
            "inputs": [
                {
                    "namespace": inp.namespace,
                    "name": inp.name,
                    "facets": inp.facets
                } for inp in event.inputs
            ],
            "outputs": [
                {
                    "namespace": out.namespace,
                    "name": out.name,
                    "facets": self._serialize_facets(out.facets)
                } for out in event.outputs
            ],
            "producer": event.producer,
            "schemaURL": event.schemaURL
        }
        
        # Use the hardcoded URL since we can't access transport config
        url = "https://ml-lineage-api.default-tenant.app.iguazio-dev.safaricom.net/api/v1/lineage"
        
        headers = {
            'Content-Type': 'application/json'
        }
        
        response = requests.post(
            url,
            data=json.dumps(event_dict),
            headers=headers,
            timeout=5,
            verify=False
        )
        response.raise_for_status()
        
        if column_lineage:
            logger.info(f"✅ Emitted lineage via HTTP with column lineage for dataset: {dataset_name}")
        else:
            logger.info(f"✅ Emitted lineage via HTTP for dataset: {dataset_name}")

    def _log_event_for_debug(self, event):
        """Log event structure for debugging."""
        import json
        try:
            event_dict = {
                "eventType": "COMPLETE",  # String for JSON serialization
                "eventTime": event.eventTime,
                "run": {
                    "runId": event.run.runId,
                    "facets": event.run.facets
                },
                "job": {
                    "namespace": event.job.namespace,
                    "name": event.job.name,
                    "facets": event.job.facets
                },
                "inputs": [
                    {
                        "namespace": inp.namespace,
                        "name": inp.name,
                        "facets": inp.facets
                    } for inp in event.inputs
                ],
                "outputs": [
                    {
                        "namespace": out.namespace,
                        "name": out.name,
                        "facets": self._serialize_facets(out.facets)
                    } for out in event.outputs
                ],
                "producer": event.producer,
                "schemaURL": event.schemaURL
            }
            logger.error(f"Event structure: {json.dumps(event_dict, indent=2, default=str)}")
        except Exception as debug_e:
            logger.error(f"Could not serialize event for debugging: {debug_e}")

    def _emit_pipeline_summary(self, pipeline_run: PipelineRun):
        """Emit a summary event for the completed pipeline."""
        logger.info(f"Pipeline {pipeline_run.pipeline_name} summary:")
        logger.info(f"  - Created {len(pipeline_run.created_datasets)} datasets")
        logger.info(f"  - Consumed {len(pipeline_run.consumed_datasets)} datasets")
        logger.info(f"  - Executed {len(pipeline_run.step_runs)} steps")
        logger.info(f"  - Duration: {dt.datetime.now(dt.timezone.utc) - pipeline_run.start_time}")


# ----------------------------------------------------------------------------
# Global instance
# ----------------------------------------------------------------------------

_default_emitter = None

def create_emitter(namespace: str = "default", **kwargs) -> AutoLineageEmitter:
    """Create or get the default emitter instance."""
    global _default_emitter
    if _default_emitter is None:
        _default_emitter = AutoLineageEmitter(namespace=namespace, **kwargs)
    return _default_emitter


# ----------------------------------------------------------------------------
# Column Lineage Helper Functions
# ----------------------------------------------------------------------------

def add_column_transformation(
    source_columns: t.List[str],
    target_column: str,
    transformation_type: str = "IDENTITY",
    description: str = None
):
    """
    Manually add a column transformation to the current tracking context.
    
    Args:
        source_columns: List of source column names
        target_column: Target column name
        transformation_type: Type of transformation (DIRECT, IDENTITY, etc.)
        description: Optional description of the transformation
    """
    _column_tracker.add_column_mapping(
        source_columns, target_column, transformation_type, description
    )


@contextmanager
def column_lineage_context(source_dataset: str, target_dataset: str):
    """
    Context manager for manual column lineage tracking.
    
    Usage:
        with column_lineage_context("input_data", "output_data") as tracker:
            tracker.add_transformation(["col1", "col2"], "new_col", "IDENTITY")
            # ... perform transformations ...
    """
    mapping = _column_tracker.start_transformation(source_dataset, target_dataset)
    try:
        yield mapping
    finally:
        pass  # Mapping is automatically stored


def manual_column_mapping(
    source_dataset: str,
    target_dataset: str,
    mappings: t.Dict[str, t.Union[str, t.List[str]]]
):
    """
    Decorator to manually specify column lineage mappings.
    
    Args:
        source_dataset: Name of the source dataset
        target_dataset: Name of the target dataset
        mappings: Dictionary mapping target columns to source columns
                 e.g., {"new_col": "old_col", "derived_col": ["col1", "col2"]}
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create column lineage mapping
            mapping = ColumnLineageMapping(source_dataset, target_dataset)
            
            for target_col, source_cols in mappings.items():
                if isinstance(source_cols, str):
                    source_cols = [source_cols]
                
                mapping.add_transformation(
                    source_cols=source_cols,
                    target_col=target_col,
                    transformation_type="DIRECT" if len(source_cols) == 1 else "IDENTITY",
                    description=f"Mapping from {source_cols} to {target_col}"
                )
            
            # Store in tracker
            _column_tracker.mappings[target_dataset] = mapping
            
            # Execute function
            return func(*args, **kwargs)
        return wrapper
    return decorator


# ----------------------------------------------------------------------------
# Enhanced Decorators for automatic lineage capture
# ----------------------------------------------------------------------------

def capture_lineage(
    job_name: str,
    dataset_name: str = None,
    description: str = "",
    input_datasets: t.Optional[t.List[str]] = None,
    output_uri: str = None,
    mark_as_output: bool = True,
    owners: t.Optional[t.List[dict]] = None,
    code_repo_url: str = None,
    code_branch: str = None,
    code_version: str = None,
    # NEW: Column lineage parameters
    auto_detect_column_lineage: bool = False,
    source_dataset_for_lineage: str = None,
    **emit_kwargs
):
    """
    Decorator to automatically emit lineage for a function returning a DataFrame.

    Parameters:
        job_name: The OpenLineage job name.
        dataset_name: The dataset name (optional, defaults to function name).
        description: Job description.
        input_datasets: List of upstream dataset names.
        output_uri: URI for the output dataset.
        mark_as_output: Whether to mark as an output dataset.
        owners: Optional owner metadata.
        code_repo_url/code_branch/code_version: Optional code metadata.
        auto_detect_column_lineage: Whether to auto-detect column transformations from code.
        source_dataset_for_lineage: Source dataset name for column lineage.
        **emit_kwargs: Additional arguments passed to emit_for_dataframe.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            emitter = create_emitter()
            ds_name = dataset_name or func.__name__
            
            # Auto-detect column lineage if enabled
            column_mapping = None
            if auto_detect_column_lineage and source_dataset_for_lineage:
                column_mapping = _auto_detect_column_lineage(func, source_dataset_for_lineage, ds_name)
           
            # Execute the function
            result = func(*args, **kwargs)
           
            # Handle single DataFrame
            if isinstance(result, pd.DataFrame):
                emitter.emit_for_dataframe(
                    result,
                    job_name=job_name,
                    dataset_name=ds_name,
                    description=description,
                    input_datasets=input_datasets,
                    output_uri=output_uri,
                    mark_as_output=mark_as_output,
                    owners=owners,
                    code_repo_url=code_repo_url,
                    code_branch=code_branch,
                    code_version=code_version,
                    column_lineage=column_mapping,
                    **emit_kwargs
                )
            # Handle dict of DataFrames
            elif isinstance(result, dict) and all(isinstance(df, pd.DataFrame) for df in result.values()):
                emitter.emit_for_multiple_dataframes(
                    dfs=result,
                    job_name=job_name,
                    description=description,
                    input_datasets=input_datasets,
                    owners=owners,
                    code_repo_url=code_repo_url,
                    code_branch=code_branch,
                    code_version=code_version,
                    **emit_kwargs
                )
            else:
                raise TypeError("capture_lineage decorator only supports pandas DataFrame or dict of DataFrames as return value.")
           
            return result
        return wrapper
    return decorator


def capture_column_lineage(
    job_name: str,
    dataset_name: str = None,
    source_dataset: str = None,
    description: str = "",
    auto_detect: bool = True,
    **emit_kwargs
):
    """
    Decorator to automatically capture column-level lineage for DataFrame operations.
    
    Args:
        job_name: OpenLineage job name
        dataset_name: Output dataset name (defaults to function name)
        source_dataset: Input dataset name for column lineage
        description: Job description
        auto_detect: Whether to auto-detect column transformations from code
        **emit_kwargs: Additional arguments for emit_for_dataframe
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            emitter = create_emitter()
            ds_name = dataset_name or func.__name__
            src_dataset = source_dataset or f"{func.__name__}_input"
            
            # Auto-detect column lineage if enabled
            column_mapping = None
            if auto_detect:
                column_mapping = _auto_detect_column_lineage(func, src_dataset, ds_name)
            
            # Execute the function
            result = func(*args, **kwargs)
            
            if isinstance(result, pd.DataFrame):
                emitter.emit_for_dataframe(
                    df=result,
                    job_name=job_name,
                    dataset_name=ds_name,
                    description=description,
                    column_lineage=column_mapping,
                    source_dataset_for_lineage=src_dataset,
                    **emit_kwargs
                )
            else:
                raise TypeError("capture_column_lineage decorator only supports pandas DataFrame as return value.")
            
            return result
        return wrapper
    return decorator


# ----------------------------------------------------------------------------
# Convenience functions
# ----------------------------------------------------------------------------

@contextmanager
def pipeline(name: str, namespace: str = "ml-pipeline", **kwargs):
    """Convenience function for pipeline context."""
    emitter = create_emitter()
    with emitter.pipeline(name, namespace, **kwargs) as pipeline_id:
        yield pipeline_id


def emit_dataframe_lineage(df: pd.DataFrame, job_name: str, dataset_name: str, **kwargs):
    """Convenience function to emit lineage for a DataFrame."""
    emitter = create_emitter()
    return emitter.emit_for_dataframe(df, job_name, dataset_name, **kwargs)

# ----------------------------------------------------------------------------
# SQL Tracking Utilities
# ----------------------------------------------------------------------------

def track_sql(query: str, dialect: str = "sql", description: str = None, execution_time_ms: float = None):
    """Track a SQL query in the global context."""
    _sql_context.add_query(query, dialect, description, execution_time_ms)


def clear_sql_context():
    """Clear all tracked SQL queries."""
    _sql_context.clear()


@contextmanager
def sql_tracking(auto_clear: bool = True):
    """Context manager for SQL query tracking."""
    queries_at_start = len(_sql_context.queries)
    try:
        yield _sql_context
    finally:
        queries_tracked = len(_sql_context.queries) - queries_at_start
        if queries_tracked > 0:
            logger.info(f"Tracked {queries_tracked} SQL queries")
        if auto_clear:
            _sql_context.clear()


@contextmanager
def disable_sql_tracking():
    """Temporarily disable SQL tracking."""
    _sql_context.disable()
    try:
        yield
    finally:
        _sql_context.enable()


def capture_lineage_extended(
    job_name: str,
    dataset_name: str = None,
    description: str = "",
    input_datasets: t.Optional[t.List[str]] = None,
    owners: t.Optional[t.List[dict]] = None,
    code_repo_url: str = None,
    code_branch: str = None,
    code_version: str = None,
    job_tags: t.Optional[t.List[str]] = None,
    dataset_tags: t.Optional[t.List[str]] = None,
    sql_query: t.Optional[str] = None,
    sql_dialect: str = "sql",
    capture_sql_context: bool = True,
    column_docs: t.Optional[t.Dict[str, str]] = None,
    column_tags: t.Optional[t.Dict[str, t.List[str]]] = None,
    auto_detect_column_lineage: bool = False,
    source_dataset_for_lineage: str = None,
    **emit_kwargs
):
    """Enhanced decorator with SQL tracking and tags."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            emitter = create_emitter()
            ds_name = dataset_name or func.__name__
            result = func(*args, **kwargs)
            
            if isinstance(result, pd.DataFrame):
                emitter.emit_for_dataframe(
                    result, job_name=job_name, dataset_name=ds_name, description=description,
                    input_datasets=input_datasets, owners=owners, code_repo_url=code_repo_url,
                    code_branch=code_branch, code_version=code_version, job_tags=job_tags,
                    dataset_tags=dataset_tags, sql_query=sql_query, sql_dialect=sql_dialect,
                    capture_sql_context=capture_sql_context,
                    auto_detect_column_lineage=auto_detect_column_lineage,
                    source_dataset_for_lineage=source_dataset_for_lineage, **emit_kwargs
                )
            elif isinstance(result, dict) and all(isinstance(df, pd.DataFrame) for df in result.values()):
                emitter.emit_for_multiple_dataframes(
                    dfs=result, job_name=job_name, description=description,
                    input_datasets=input_datasets, owners=owners, code_repo_url=code_repo_url,
                    code_branch=code_branch, code_version=code_version, **emit_kwargs
                )
            else:
                raise TypeError("Decorator only supports DataFrame return values")
            return result
        return wrapper
    return decorator