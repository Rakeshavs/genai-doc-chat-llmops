import sys
import os
import time
from operator import itemgetter
from typing import List, Optional, Dict, Any, Iterator

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

from multi_doc_chat.utils.model_loader import ModelLoader
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.prompts.prompt_library import PROMPT_REGISTRY
from multi_doc_chat.model.models import PromptType, ChatAnswer
from pydantic import ValidationError


class ConversationalRAG:
    """
    LCEL-based Conversational RAG with lazy retriever initialization.

    Usage:
        rag = ConversationalRAG(session_id="abc")
        rag.load_retriever_from_faiss(index_path="faiss_index/abc", k=5, index_name="index")
        answer = rag.invoke("What is ...?", chat_history=[])
    """

    def __init__(self, session_id: Optional[str], retriever=None, llm_provider: Optional[str] = None):
        try:
            self.session_id = session_id
            self.llm_provider = llm_provider

            # Load LLM and prompts once
            self.llm = self._load_llm(provider_override=llm_provider)
            self.contextualize_prompt: ChatPromptTemplate = PROMPT_REGISTRY[
                PromptType.CONTEXTUALIZE_QUESTION.value
            ]
            self.qa_prompt: ChatPromptTemplate = PROMPT_REGISTRY[
                PromptType.CONTEXT_QA.value
            ]

            # Lazy pieces
            self.retriever = retriever
            self.chain = None
            if self.retriever is not None:
                self._build_lcel_chain()

            log.info("ConversationalRAG initialized", session_id=self.session_id)
        except Exception as e:
            log.error("Failed to initialize ConversationalRAG", error=str(e))
            raise DocumentPortalException("Initialization error in ConversationalRAG", sys)

    # ---------- Public API ----------

    def load_retriever_from_faiss(
        self,
        index_path: str,
        k: int = 5,
        index_name: str = "index",
        search_type: str = "mmr",
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        search_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Load FAISS vectorstore from disk and build retriever + LCEL chain.
        
        Args:
            index_path: Path to FAISS index directory
            k: Number of documents to return
            index_name: Name of the index file
            search_type: Type of search ("similarity", "mmr", "similarity_score_threshold")
            fetch_k: Number of documents to fetch before MMR re-ranking (only for MMR)
            lambda_mult: Diversity parameter for MMR (0=max diversity, 1=max relevance)
            search_kwargs: Custom search kwargs (overrides other parameters if provided)
        """
        try:
            if not os.path.isdir(index_path):
                raise FileNotFoundError(f"FAISS index directory not found: {index_path}")

            embeddings = ModelLoader().load_embeddings()
            vectorstore = FAISS.load_local(
                index_path,
                embeddings,
                index_name=index_name,
                allow_dangerous_deserialization=True,  # ok if you trust the index
            )

            if search_kwargs is None:
                search_kwargs = {"k": k}
                if search_type == "mmr":
                    search_kwargs["fetch_k"] = fetch_k
                    search_kwargs["lambda_mult"] = lambda_mult

            self.retriever = vectorstore.as_retriever(
                search_type=search_type, search_kwargs=search_kwargs
            )
            self._build_lcel_chain()

            log.info(
                "FAISS retriever loaded successfully",
                index_path=index_path,
                index_name=index_name,
                search_type=search_type,
                k=k,
                fetch_k=fetch_k if search_type == "mmr" else None,
                lambda_mult=lambda_mult if search_type == "mmr" else None,
                session_id=self.session_id,
            )
            return self.retriever

        except Exception as e:
            log.error("Failed to load retriever from FAISS", error=str(e))
            raise DocumentPortalException("Loading error in ConversationalRAG", sys)

    def invoke(self, user_input: str, chat_history: Optional[List[BaseMessage]] = None) -> str:
        """Invoke the LCEL pipeline."""
        try:
            if self.chain is None:
                raise DocumentPortalException(
                    "RAG chain not initialized. Call load_retriever_from_faiss() before invoke().", sys
                )
            chat_history = chat_history or []
            payload = {"input": user_input, "chat_history": chat_history}
            answer = self.chain.invoke(payload)
            if not answer:
                log.warning(
                    "No answer generated", user_input=user_input, session_id=self.session_id
                )
                return "no answer generated."
            # Validate answer type and length using Pydantic model
            try:
                validated = ChatAnswer(answer=str(answer))
                answer = validated.answer
            except ValidationError as ve:
                log.error("Invalid chat answer", error=str(ve))
                raise DocumentPortalException("Invalid chat answer", sys)
            log.info(
                "Chain invoked successfully",
                session_id=self.session_id,
                user_input=user_input,
                answer_preview=str(answer)[:150],
            )
            return answer
        except Exception as e:
            log.error("Failed to invoke ConversationalRAG", error=str(e))
            raise DocumentPortalException("Invocation error in ConversationalRAG", sys)

    def invoke_with_trace(
        self, user_input: str, chat_history: Optional[List[BaseMessage]] = None
    ) -> Dict[str, Any]:
        """Invoke the LCEL pipeline and return answer + per-stage telemetry."""
        try:
            if self.retriever is None:
                raise DocumentPortalException(
                    "RAG chain not initialized. Call load_retriever_from_faiss() before invoke_with_trace().", sys
                )
            chat_history = chat_history or []
            t0 = time.perf_counter()

            # Stage 1: Question contextualization
            t_rw = time.perf_counter()
            question_rewriter = (
                {"input": itemgetter("input"), "chat_history": itemgetter("chat_history")}
                | self.contextualize_prompt
                | self.llm
                | StrOutputParser()
            )
            rewritten_query = question_rewriter.invoke(
                {"input": user_input, "chat_history": chat_history}
            )
            rewrite_ms = round((time.perf_counter() - t_rw) * 1000, 1)

            # Stage 2: Retrieval (MMR / Similarity)
            t_ret = time.perf_counter()
            docs = self.retriever.invoke(rewritten_query)
            retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 1)

            formatted_context = self._format_docs(docs)

            # Stage 3: QA Synthesis
            t_gen = time.perf_counter()
            qa_chain = self.qa_prompt | self.llm | StrOutputParser()
            answer = qa_chain.invoke(
                {
                    "context": formatted_context,
                    "input": user_input,
                    "chat_history": chat_history,
                }
            )
            synthesis_ms = round((time.perf_counter() - t_gen) * 1000, 1)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)

            if not answer:
                answer = "no answer generated."
            validated = ChatAnswer(answer=str(answer))
            answer = validated.answer

            chunks_info = []
            for idx, d in enumerate(docs):
                md = getattr(d, "metadata", {}) or {}
                src = md.get("source") or md.get("file_path") or "document"
                chunks_info.append({
                    "index": idx + 1,
                    "source": os.path.basename(str(src)),
                    "page": md.get("page"),
                    "snippet": getattr(d, "page_content", str(d))[:280],
                })

            return {
                "answer": answer,
                "telemetry": {
                    "original_query": user_input,
                    "rewritten_query": rewritten_query,
                    "rewrite_ms": rewrite_ms,
                    "retrieval_ms": retrieval_ms,
                    "synthesis_ms": synthesis_ms,
                    "total_ms": total_ms,
                    "chunks_retrieved": len(chunks_info),
                    "chunks": chunks_info,
                    "approx_context_tokens": max(1, len(formatted_context) // 4),
                    "approx_answer_tokens": max(1, len(answer) // 4),
                },
            }
        except Exception as e:
            log.error("Failed to invoke ConversationalRAG with trace", error=str(e))
            raise DocumentPortalException("Invocation error in ConversationalRAG", sys)

    def stream_with_trace(
        self, user_input: str, chat_history: Optional[List[BaseMessage]] = None
    ) -> Iterator[Dict[str, Any]]:
        """Stream stage events and LLM tokens with full pipeline telemetry."""
        try:
            if self.retriever is None:
                raise DocumentPortalException(
                    "RAG chain not initialized. Call load_retriever_from_faiss() before stream_with_trace().", sys
                )
            chat_history = chat_history or []
            t0 = time.perf_counter()

            # Stage 1: Query Rewrite
            yield {"event": "stage", "data": {"stage": "rewrite", "status": "running"}}
            t_rw = time.perf_counter()
            question_rewriter = (
                {"input": itemgetter("input"), "chat_history": itemgetter("chat_history")}
                | self.contextualize_prompt
                | self.llm
                | StrOutputParser()
            )
            rewritten_query = question_rewriter.invoke(
                {"input": user_input, "chat_history": chat_history}
            )
            rewrite_ms = round((time.perf_counter() - t_rw) * 1000, 1)
            yield {
                "event": "stage",
                "data": {
                    "stage": "rewrite",
                    "status": "done",
                    "rewritten_query": rewritten_query,
                    "duration_ms": rewrite_ms,
                },
            }

            # Stage 2: Retrieval
            yield {"event": "stage", "data": {"stage": "retrieve", "status": "running"}}
            t_ret = time.perf_counter()
            docs = self.retriever.invoke(rewritten_query)
            retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 1)
            formatted_context = self._format_docs(docs)

            chunks_info = []
            for idx, d in enumerate(docs):
                md = getattr(d, "metadata", {}) or {}
                src = md.get("source") or md.get("file_path") or "document"
                chunks_info.append({
                    "index": idx + 1,
                    "source": os.path.basename(str(src)),
                    "page": md.get("page"),
                    "snippet": getattr(d, "page_content", str(d))[:280],
                })
            yield {
                "event": "stage",
                "data": {
                    "stage": "retrieve",
                    "status": "done",
                    "chunks_retrieved": len(chunks_info),
                    "chunks": chunks_info,
                    "duration_ms": retrieval_ms,
                },
            }

            # Stage 3: Synthesis (streamed)
            yield {"event": "stage", "data": {"stage": "generate", "status": "running"}}
            t_gen = time.perf_counter()
            qa_chain = self.qa_prompt | self.llm | StrOutputParser()
            full_answer_parts: List[str] = []
            for chunk in qa_chain.stream(
                {
                    "context": formatted_context,
                    "input": user_input,
                    "chat_history": chat_history,
                }
            ):
                if chunk:
                    full_answer_parts.append(chunk)
                    yield {"event": "token", "data": {"token": chunk}}

            answer = "".join(full_answer_parts) or "no answer generated."
            synthesis_ms = round((time.perf_counter() - t_gen) * 1000, 1)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)

            yield {
                "event": "done",
                "data": {
                    "answer": answer,
                    "telemetry": {
                        "original_query": user_input,
                        "rewritten_query": rewritten_query,
                        "rewrite_ms": rewrite_ms,
                        "retrieval_ms": retrieval_ms,
                        "synthesis_ms": synthesis_ms,
                        "total_ms": total_ms,
                        "chunks_retrieved": len(chunks_info),
                        "chunks": chunks_info,
                        "approx_context_tokens": max(1, len(formatted_context) // 4),
                        "approx_answer_tokens": max(1, len(answer) // 4),
                    },
                },
            }
        except Exception as e:
            log.error("Failed to stream ConversationalRAG", error=str(e))
            yield {"event": "error", "data": {"detail": str(e)}}

    # ---------- Internals ----------

    def _load_llm(self, provider_override: Optional[str] = None):
        try:
            llm = ModelLoader().load_llm(provider_override=provider_override)
            if not llm:
                raise ValueError("LLM could not be loaded")
            log.info("LLM loaded successfully", session_id=self.session_id)
            return llm
        except Exception as e:
            log.error("Failed to load LLM", error=str(e))
            raise DocumentPortalException("LLM loading error in ConversationalRAG", sys)

    @staticmethod
    def _format_docs(docs) -> str:
        return "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)

    def _build_lcel_chain(self):
        try:
            if self.retriever is None:
                raise DocumentPortalException("No retriever set before building chain", sys)

            # 1) Rewrite user question with chat history context
            question_rewriter = (
                {"input": itemgetter("input"), "chat_history": itemgetter("chat_history")}
                | self.contextualize_prompt
                | self.llm
                | StrOutputParser()
            )

            # 2) Retrieve docs for rewritten question
            retrieve_docs = question_rewriter | self.retriever | self._format_docs

            # 3) Answer using retrieved context + original input + chat history
            self.chain = (
                {
                    "context": retrieve_docs,
                    "input": itemgetter("input"),
                    "chat_history": itemgetter("chat_history"),
                }
                | self.qa_prompt
                | self.llm
                | StrOutputParser()
            )

            log.info("LCEL graph built successfully", session_id=self.session_id)
        except Exception as e:
            log.error("Failed to build LCEL chain", error=str(e), session_id=self.session_id)
            raise DocumentPortalException("Failed to build LCEL chain", sys)