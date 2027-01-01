"""Compiled LangGraph workflows for material processing and schedule generation."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from db.repository import StudyRepository
from services.llm_client import LLMClient, default_llm_client
from services.vector_store import LocalVectorStore
from workflows.nodes import (
    make_analyze_availability_node,
    make_analyze_workload_node,
    make_breakdown_tasks_node,
    make_extract_topics_node,
    make_generate_schedule_node,
    make_index_document_node,
    make_load_student_context_node,
    make_persist_results_node,
    make_process_pdf_node,
    make_summarize_material_node,
    make_track_progress_node,
    make_validate_schedule_node,
)
from workflows.state import MaterialWorkflowState, SchedulingWorkflowState


def build_material_pipeline_graph(
    repo: StudyRepository,
    llm_client: LLMClient | None = None,
    vector_store: LocalVectorStore | None = None,
):
    """Build LangGraph pipeline: PDF -> topics -> Markdown summary -> FAISS index."""
    llm = llm_client or default_llm_client
    vs = vector_store or LocalVectorStore()

    graph = StateGraph(MaterialWorkflowState)
    graph.add_node("process_pdf", make_process_pdf_node())
    graph.add_node("extract_topics", make_extract_topics_node(llm))
    graph.add_node("summarize_material", make_summarize_material_node(llm))
    graph.add_node("index_document", make_index_document_node(vs, repo))

    graph.add_edge(START, "process_pdf")
    graph.add_conditional_edges(
        "process_pdf",
        lambda st: "end" if st.get("error") else "extract_topics",
        {"end": END, "extract_topics": "extract_topics"},
    )
    graph.add_edge("extract_topics", "summarize_material")
    graph.add_edge("summarize_material", "index_document")
    graph.add_edge("index_document", END)
    return graph.compile()


def build_scheduling_graph(
    repo: StudyRepository,
    llm_client: LLMClient | None = None,
):
    """Build LangGraph scheduling pipeline with validation and persistence."""
    llm = llm_client or default_llm_client

    graph = StateGraph(SchedulingWorkflowState)
    graph.add_node("load_context", make_load_student_context_node(repo))
    graph.add_node("analyze_workload", make_analyze_workload_node(llm))
    graph.add_node("analyze_availability", make_analyze_availability_node())
    graph.add_node("breakdown_tasks", make_breakdown_tasks_node())
    graph.add_node("generate_schedule", make_generate_schedule_node())
    graph.add_node("validate_schedule", make_validate_schedule_node())
    graph.add_node("track_progress", make_track_progress_node(repo))
    graph.add_node("persist_results", make_persist_results_node(repo))

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "analyze_workload")
    graph.add_edge("analyze_workload", "analyze_availability")
    graph.add_edge("analyze_availability", "breakdown_tasks")
    graph.add_edge("breakdown_tasks", "generate_schedule")
    graph.add_edge("generate_schedule", "validate_schedule")
    graph.add_conditional_edges(
        "validate_schedule",
        lambda state: "track" if state.get("validation_passed") else "end",
        {"track": "track_progress", "end": END},
    )
    graph.add_edge("track_progress", "persist_results")
    graph.add_edge("persist_results", END)
    return graph.compile()
