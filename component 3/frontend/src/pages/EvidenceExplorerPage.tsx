import { useState, type FormEvent } from "react";
import { ArrowRight, Search, SlidersHorizontal } from "lucide-react";
import { api, APIError } from "../api/client";
import type { EvidenceSearchResponse } from "../api/types";
import { EvidenceCard } from "../components/EvidenceCard";
import { PageIntro } from "../components/PageIntro";
import { ErrorState, InfoState, LoadingState } from "../components/StatusMessage";

export function EvidenceExplorerPage() {
  const [query, setQuery] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [modality, setModality] = useState<"" | "text" | "image">("");
  const [topK, setTopK] = useState(5);
  const [results, setResults] = useState<EvidenceSearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function search(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setResults(await api.searchEvidence({
        query: query.trim(),
        top_k: topK,
        ...(datasetId.trim() ? { dataset_id: datasetId.trim() } : {}),
        ...(modality ? { modality } : {}),
      }));
    } catch (err) {
      setResults(null);
      setError(err instanceof APIError ? err.message : "Evidence search could not be completed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-stack">
      <PageIntro eyebrow="RETRIEVAL WORKSPACE" title="Evidence explorer" description="Search the configured corpus and inspect the evidence text, source details, and retrieval provenance." />
      <form className="panel evidence-search-panel" onSubmit={search}>
        <div className="search-field-wrap"><Search size={19} /><input aria-label="Search evidence" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Describe the claim or evidence you are looking for..." maxLength={20_000} required /></div>
        <button className="button button-primary" type="submit" disabled={!query.trim() || loading}>{loading ? "Searching..." : "Search evidence"}<ArrowRight size={16} /></button>
        <div className="search-filters">
          <div><label htmlFor="evidence-dataset">Dataset ID</label><input id="evidence-dataset" value={datasetId} onChange={(event) => setDatasetId(event.target.value)} placeholder="All configured datasets" maxLength={128} /></div>
          <div><label htmlFor="evidence-modality">Modality</label><select id="evidence-modality" value={modality} onChange={(event) => setModality(event.target.value as typeof modality)}><option value="">All supported</option><option value="text">Text</option><option value="image">Image-derived</option></select></div>
          <div><label htmlFor="evidence-count">Top results</label><select id="evidence-count" value={topK} onChange={(event) => setTopK(Number(event.target.value))}>{[5, 10, 20, 50, 100].map((count) => <option key={count} value={count}>{count}</option>)}</select></div>
        <div className="search-method-note"><SlidersHorizontal size={15} /><span>Vector retrieval · exact duplicate filtering · named publisher alignment</span></div>
        </div>
        <p className="score-disclaimer">Similarity and cosine distance describe vector retrieval; neither is a probability that a claim is true.</p>
      </form>

      {error && <ErrorState message={error} retry={() => void search()} />}
      {loading && <LoadingState label="Searching the evidence corpus" />}

      {results && !loading && (
        <section className="panel explorer-results-panel">
          <div className="section-heading"><div><div className="eyebrow">SEARCH RESULTS</div><h2>Retrieved evidence</h2><p>Query: “{results.query}”</p></div><span className="soft-count">{results.count} records</span></div>
          {results.count ? <div className="evidence-list">{results.results.map((evidence, index) => <EvidenceCard key={evidence.evidence_id} evidence={evidence} rank={index + 1} />)}</div> : <InfoState title="No evidence was retrieved">Try a different query or check that the selected dataset contains indexed records.</InfoState>}
        </section>
      )}

      {!results && !error && !loading && <div className="panel explorer-empty"><div className="empty-icon"><Search size={22} /></div><h2>Start with a claim or topic</h2><p>Results will show the records actually returned by the configured retrieval pipeline.</p></div>}
    </div>
  );
}
