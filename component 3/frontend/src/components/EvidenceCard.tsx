import { ArrowUpRight, FileText, Link2 } from "lucide-react";
import type { EvidenceRecord } from "../api/types";

function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function safeHttpUrl(value?: string | null) {
  if (!value) return undefined;
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) ? url.toString() : undefined;
  } catch {
    return undefined;
  }
}

export function EvidenceCard({ evidence, rank }: { evidence: EvidenceRecord; rank?: number }) {
  const metadata = evidence.metadata || {};
  const source = typeof metadata.source === "object" && metadata.source !== null
    ? metadata.source as Record<string, unknown>
    : {};
  const title = evidence.source_title
    || stringValue(metadata.title)
    || stringValue(metadata.source_title)
    || stringValue(source.title)
    || evidence.source_name
    || stringValue(metadata.source_name)
    || stringValue(source.name)
    || "Source title not provided";
  const sourceUrl = safeHttpUrl(evidence.source_url || stringValue(metadata.source_url) || stringValue(source.url));
  const sourceName = evidence.source_name || stringValue(metadata.source_name) || stringValue(metadata.publisher) || stringValue(source.name);
  const sourceReference = stringValue(metadata.source_reference) || stringValue(source.document_reference);
  const score = typeof evidence.similarity === "number" ? evidence.similarity : undefined;

  return (
    <article className="evidence-card">
      <div className="evidence-card-head">
        <div className="evidence-index"><FileText size={15} />{rank ? `EVIDENCE ${String(rank).padStart(2, "0")}` : "EVIDENCE RECORD"}</div>
        {score !== undefined && <div className="score-pill">Vector similarity <strong>{score.toFixed(3)}</strong></div>}
      </div>
      <h3>{title}</h3>
      {sourceName && <div className="source-name">{sourceName}</div>}
      <p className="evidence-excerpt">{evidence.extracted_content || "No extracted text was returned."}</p>
      <div className="evidence-card-foot">
        <code>{evidence.evidence_id}</code>
        <div className="evidence-links">
          {typeof evidence.reranking_score === "number" && <span className="score-detail">Lexical rerank {evidence.reranking_score.toFixed(3)}</span>}
          {sourceUrl ? <a href={sourceUrl} target="_blank" rel="noreferrer"><Link2 size={14} /> Open source <ArrowUpRight size={13} /></a> : <span className="muted-label">Source URL unavailable</span>}
        </div>
      </div>
      <details className="provenance-details">
        <summary>Provenance details</summary>
        <dl>
          <div><dt>Content ID</dt><dd>{evidence.content_id || "Not provided"}</dd></div>
          <div><dt>Dataset</dt><dd>{evidence.dataset_id || "Unscoped"}</dd></div>
          <div><dt>Modality</dt><dd>{evidence.modality || "Not provided"}</dd></div>
          <div><dt>Evidence type</dt><dd>{evidence.evidence_type || "Not provided"}</dd></div>
          <div><dt>Source reference</dt><dd>{sourceReference || "Not provided"}</dd></div>
          <div><dt>Processing model</dt><dd>{evidence.processing_model || "Not provided"}</dd></div>
          {typeof evidence.cosine_distance === "number" && <div><dt>Cosine distance</dt><dd>{evidence.cosine_distance.toFixed(4)}</dd></div>}
        </dl>
      </details>
    </article>
  );
}
