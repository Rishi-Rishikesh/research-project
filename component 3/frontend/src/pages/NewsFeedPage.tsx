import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import { ArrowLeft, ArrowRight, CalendarDays, ChevronDown, CircleAlert, Database, FileText, Filter, MessageCircle, Newspaper, Search, ShieldCheck, X } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { api, APIError } from "../api/client";
import type { AnalysisResponse, DatasetPost, DatasetSummary, GroundedClaim } from "../api/types";
import { EvidenceCard } from "../components/EvidenceCard";
import { ErrorState, InfoState, LoadingState } from "../components/StatusMessage";
import { PageIntro } from "../components/PageIntro";
import { FeedbackDialog, type FeedbackTarget } from "../components/FeedbackDialog";
import { PostChatPanel } from "../components/PostChatPanel";

const PAGE_SIZE = 24;
type InvestigationTab = "overview" | "evidence" | "chat";

function stringValue(value: unknown): string | undefined {
  if (typeof value === "string" && value.trim()) return value.trim();
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return undefined;
}

function originalFields(post: DatasetPost): Record<string, unknown> {
  const original = post.metadata?.original_fields;
  return original && typeof original === "object" && !Array.isArray(original) ? original as Record<string, unknown> : {};
}

function field(post: DatasetPost, names: string[]): string | undefined {
  const fields = originalFields(post);
  for (const name of names) {
    const direct = fields[name] ?? post.metadata?.[name];
    if (direct !== undefined && direct !== null) {
      const result = stringValue(direct);
      if (result) return result;
    }
  }
  const wanted = new Set(names.map((name) => name.toLowerCase()));
  for (const [key, value] of Object.entries(fields)) {
    if (wanted.has(key.toLowerCase())) {
      const result = stringValue(value);
      if (result) return result;
    }
  }
  return undefined;
}

function safeHttpUrl(value?: string) {
  if (!value) return undefined;
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:" ? url.toString() : undefined;
  } catch { return undefined; }
}

function postTitle(post: DatasetPost) {
  return field(post, ["headline", "title", "news_title", "article_title"]) || "News post";
}

function postImage(post: DatasetPost) {
  return safeHttpUrl(field(post, ["image_url", "image", "media_url", "photo_url", "thumbnail"]));
}

function baselineExplanation(post: DatasetPost) {
  return field(post, ["baseline_explanation", "c2_explanation", "prediction_explanation", "explanation"]);
}

function dateValue(post: DatasetPost) {
  return field(post, ["published_at", "published_date", "date", "publication_date", "created_at"]);
}

function labelKey(value: string | null) {
  return value?.trim().toLowerCase() || "unknown";
}

function classificationClass(value: string | null | undefined) {
  const normalized = value?.trim().toLowerCase();
  if (normalized === "fake") return "classification-fake";
  if (normalized === "real") return "classification-real";
  if (!normalized || normalized === "unknown" || normalized === "unavailable" || normalized === "not available") return "classification-unknown";
  return "classification-neutral";
}

function claimLabel(status: GroundedClaim["support_status"]) {
  if (status === "supported") return "Supported by supplied text";
  if (status === "unsupported") return "Not found in cited text";
  return "Unverifiable from supplied text";
}

function xaiPayload(analysis: AnalysisResponse | null) {
  const fromAnalysis = analysis?.xai_outputs;
  return fromAnalysis && Object.keys(fromAnalysis).length ? fromAnalysis : null;
}

export function NewsFeedPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [posts, setPosts] = useState<DatasetPost[]>([]);
  const [total, setTotal] = useState(0);
  const [loadingDatasets, setLoadingDatasets] = useState(true);
  const [loadingPosts, setLoadingPosts] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [labelFilter, setLabelFilter] = useState("all");
  const [typeFilter, setTypeFilter] = useState("all");
  const [sortOrder, setSortOrder] = useState("newest");
  const [offset, setOffset] = useState(0);
  const [activePost, setActivePost] = useState<DatasetPost | null>(null);
  const [activeTab, setActiveTab] = useState<InvestigationTab>("overview");
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [feedbackTarget, setFeedbackTarget] = useState<FeedbackTarget | null>(null);
  const modalRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const datasetId = searchParams.get("dataset") || "";
  const selectedDataset = datasets.find((dataset) => dataset.dataset_id === datasetId) || null;

  useEffect(() => {
    let cancelled = false;
    api.listDatasets().then((items) => {
      if (cancelled) return;
      setDatasets(items);
      const fromUrl = searchParams.get("dataset") || "";
      if (!fromUrl && items[0]) setSearchParams({ dataset: items[0].dataset_id }, { replace: true });
      else if (fromUrl && !items.some((item) => item.dataset_id === fromUrl)) setError("That dataset is no longer available. Choose another dataset.");
    }).catch((reason: unknown) => {
      if (!cancelled) setError(reason instanceof APIError ? reason.message : "Datasets could not be loaded.");
    }).finally(() => { if (!cancelled) setLoadingDatasets(false); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!datasetId || !datasets.some((dataset) => dataset.dataset_id === datasetId)) {
      setPosts([]);
      setTotal(0);
      return;
    }
    let cancelled = false;
    setLoadingPosts(true);
    setError(null);
    api.listDatasetPosts(datasetId, PAGE_SIZE, offset).then((result) => {
      if (cancelled) return;
      setPosts(result.posts);
      setTotal(result.total);
    }).catch((reason: unknown) => {
      if (!cancelled) {
        setPosts([]);
        setTotal(0);
        setError(reason instanceof APIError ? reason.message : "Posts could not be loaded.");
      }
    }).finally(() => { if (!cancelled) setLoadingPosts(false); });
    return () => { cancelled = true; };
  }, [datasetId, offset, datasets]);

  useEffect(() => {
    if (!activePost) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();
    let cancelled = false;
    setAnalysis(null);
    setAnalysisError(null);
    setAnalysisLoading(true);
    api.analyze({
      content: activePost.content,
      content_id: activePost.content_id,
      dataset_id: activePost.dataset_id,
      ...(activePost.source_url ? { source_url: activePost.source_url } : {}),
      question: "What does the available evidence say about this post?",
    }).then((result) => { if (!cancelled) setAnalysis(result); }).catch((reason: unknown) => {
      if (!cancelled) setAnalysisError(reason instanceof APIError ? reason.message : "The post investigation could not be loaded.");
    }).finally(() => { if (!cancelled) setAnalysisLoading(false); });
    return () => {
      cancelled = true;
      document.body.style.overflow = previousOverflow;
    };
  }, [activePost]);

  const availableLabels = useMemo(() => [...new Map(posts.map((post) => post.ground_truth_label?.trim()).filter((value): value is string => Boolean(value)).map((value) => [labelKey(value), value] as const)).values()].sort((a, b) => a.localeCompare(b)), [posts]);
  const visiblePosts = useMemo(() => posts.filter((post) => {
    const searchTarget = `${postTitle(post)} ${post.content} ${field(post, ["source", "publisher", "source_name"]) || ""}`.toLowerCase();
    const matchesSearch = !search.trim() || searchTarget.includes(search.trim().toLowerCase());
    const matchesLabel = labelFilter === "all" || (labelFilter === "__unlabelled__" ? !post.ground_truth_label : labelKey(post.ground_truth_label) === labelFilter);
    const matchesType = typeFilter === "all" || (typeFilter === "image" ? Boolean(postImage(post)) : !postImage(post));
    return matchesSearch && matchesLabel && matchesType;
  }).sort((a, b) => {
    if (sortOrder === "title-asc") return postTitle(a).localeCompare(postTitle(b));
    if (sortOrder === "title-desc") return postTitle(b).localeCompare(postTitle(a));
    const aDate = Date.parse(dateValue(a) || "") || 0;
    const bDate = Date.parse(dateValue(b) || "") || 0;
    return sortOrder === "oldest" ? aDate - bDate : bDate - aDate;
  }), [posts, search, labelFilter, typeFilter, sortOrder]);

  function chooseDataset(nextId: string) {
    setOffset(0);
    setSearch("");
    setLabelFilter("all");
    setSearchParams(nextId ? { dataset: nextId } : {});
  }

  function openPost(post: DatasetPost, event: ReactMouseEvent<HTMLButtonElement>) {
    triggerRef.current = event.currentTarget;
    setActiveTab("overview");
    setAnalysis(null);
    setActivePost(post);
  }

  function closePost() {
    setActivePost(null);
    setAnalysis(null);
    setAnalysisError(null);
    setActiveTab("overview");
    window.requestAnimationFrame(() => triggerRef.current?.focus());
  }

  function handleModalKeys(event: KeyboardEvent<HTMLElement>) {
    if (event.key === "Escape") closePost();
    if (event.key === "Tab" && modalRef.current) {
      const focusable = [...modalRef.current.querySelectorAll<HTMLElement>("button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex='-1'])")];
      const first = focusable[0];
      const last = focusable.at(-1);
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last?.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first?.focus();
      }
    }
  }

  const currentIndex = activePost ? posts.findIndex((post) => post.content_id === activePost.content_id) : -1;
  const currentImage = activePost ? postImage(activePost) : undefined;
  const currentBaseline = activePost ? baselineExplanation(activePost) : undefined;
  const xai = xaiPayload(analysis);

  return (
    <div className="page-stack workspace-page news-feed-page">
      <PageIntro eyebrow="LIVE INVESTIGATION DESK" title="News Feed" description="Browse dataset posts, open an investigation, and review only the labels, predictions, evidence, and explanations actually returned by TruthLens." actions={selectedDataset ? <span className="selected-dataset-chip"><Database size={14} /> {selectedDataset.name}</span> : undefined} />

      <section className="feed-controls panel">
        <div className="feed-dataset-field"><label htmlFor="feed-dataset">Dataset</label><div className="select-shell"><Database size={16} /><select id="feed-dataset" value={datasetId} onChange={(event) => chooseDataset(event.target.value)} disabled={loadingDatasets || !datasets.length}>
          <option value="">Select a dataset</option>{datasets.map((dataset) => <option value={dataset.dataset_id} key={dataset.dataset_id}>{dataset.name} · {dataset.content_count} posts</option>)}
        </select><ChevronDown size={15} /></div></div>
        <div className="feed-search-field"><label htmlFor="feed-search">Search posts</label><div className="search-input-shell"><Search size={16} /><input id="feed-search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search headlines, text, publishers…" /><button type="button" aria-label="Clear search" onClick={() => setSearch("")} disabled={!search}><X size={15} /></button></div></div>
        <div className="feed-filter-field"><label htmlFor="label-filter"><Filter size={13} /> Ground-truth label</label><select id="label-filter" value={labelFilter} onChange={(event) => setLabelFilter(event.target.value)}><option value="all">All labels</option><option value="__unlabelled__">Unknown / unlabelled</option>{availableLabels.map((label) => <option key={labelKey(label)} value={labelKey(label)}>{label}</option>)}</select></div>
        <div className="feed-filter-field"><label htmlFor="type-filter">Content type</label><select id="type-filter" value={typeFilter} onChange={(event) => setTypeFilter(event.target.value)}><option value="all">All content</option><option value="text">Text posts</option><option value="image">Posts with image</option></select></div>
        <div className="feed-filter-field"><label htmlFor="sort-order">Sort</label><select id="sort-order" value={sortOrder} onChange={(event) => setSortOrder(event.target.value)}><option value="newest">Newest first</option><option value="oldest">Oldest first</option><option value="title-asc">Title A–Z</option><option value="title-desc">Title Z–A</option></select></div>
      </section>

      {error && <ErrorState message={error} retry={() => { setError(null); setLoadingDatasets(true); void api.listDatasets().then(setDatasets).catch((reason: unknown) => setError(reason instanceof APIError ? reason.message : "Datasets could not be loaded.")).finally(() => setLoadingDatasets(false)); }} />}
      {loadingDatasets ? <section className="panel"><LoadingState label="Loading datasets" /></section> : error && !datasets.length ? null : !datasets.length ? <section className="feed-empty panel"><Database size={24} /><h2>No datasets to browse</h2><p>Upload a CSV dataset before opening the News Feed.</p><Link className="button button-primary" to="/datasets">Go to Datasets <ArrowRight size={15} /></Link></section> : !datasetId ? <section className="feed-empty panel"><Newspaper size={24} /><h2>Choose a dataset</h2><p>Select a dataset above to see its posts in the feed.</p></section> : loadingPosts ? <section className="panel"><LoadingState label="Loading posts from this dataset" /></section> : error ? null : !visiblePosts.length ? <section className="feed-empty panel"><Search size={23} /><h2>No posts match these filters</h2><p>Try a different search or clear the label and content filters.</p><button className="button button-outline" onClick={() => { setSearch(""); setLabelFilter("all"); setTypeFilter("all"); }}>Clear filters</button></section> : <>
        <div className="feed-result-bar"><span><strong>{total.toLocaleString()}</strong> posts in <strong>{selectedDataset?.name}</strong></span><small>Showing {visiblePosts.length} on this page · Search filters this page</small></div>
        <section className="news-card-grid" aria-label="News posts">
          {visiblePosts.map((post) => {
            const headline = postTitle(post);
            const publisher = field(post, ["publisher", "source", "source_name", "author"]);
            const published = dateValue(post);
            const image = postImage(post);
            return <button type="button" className="news-post-card" key={post.content_id} onClick={(event) => openPost(post, event)} aria-label={`Investigate ${headline}`}>
              {image ? <img className="news-post-image" src={image} alt="" loading="lazy" /> : <div className="news-post-image-placeholder"><Newspaper size={21} /><span>NEWS POST</span></div>}
              <div className="news-post-content"><div className="news-card-topline"><span className="news-mark"><i /> DATASET POST</span>{post.ground_truth_label ? <span className={`dataset-label-pill ${classificationClass(post.ground_truth_label)}`}>Ground truth · {post.ground_truth_label}</span> : <span className="unknown-label-pill classification-unknown">Label unavailable</span>}</div>
                <h2>{headline}</h2><p className="news-post-excerpt">{post.content}</p>
                <div className="news-post-meta">{publisher && <span>{publisher}</span>}{published && <span><CalendarDays size={13} /> {published}</span>}</div>
                <div className="news-card-footer"><span>C2 prediction · <strong className={classificationClass(post.prediction)}>{post.prediction || "Not available"}</strong></span><span className="investigate-link">Investigate <ArrowRight size={15} /></span></div>
              </div>
            </button>;
          })}
        </section>
        {total > PAGE_SIZE && <nav className="feed-pagination" aria-label="News feed pages"><button className="button button-outline" disabled={offset === 0 || loadingPosts} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}><ArrowLeft size={15} /> Previous</button><span>Page {Math.floor(offset / PAGE_SIZE) + 1} of {Math.ceil(total / PAGE_SIZE)}</span><button className="button button-outline" disabled={offset + PAGE_SIZE >= total || loadingPosts} onClick={() => setOffset(offset + PAGE_SIZE)}>Next <ArrowRight size={15} /></button></nav>}
      </>}

      {activePost && <div className="investigation-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) closePost(); }}>
        <section className="investigation-modal" role="dialog" aria-modal="true" aria-labelledby="investigation-title" tabIndex={-1} ref={modalRef} onKeyDown={handleModalKeys}>
          <header className="investigation-header"><div><p className="eyebrow">POST INVESTIGATION · {currentIndex >= 0 ? `POST ${String(offset + currentIndex + 1).padStart(2, "0")}` : "SELECTED POST"}</p><h2 id="investigation-title">{postTitle(activePost)}</h2></div><button ref={closeRef} className="icon-button dialog-close" type="button" aria-label="Close investigation" onClick={closePost}><X size={20} /></button></header>
          <div className="investigation-tags"><span className="investigation-dataset">{selectedDataset?.name || activePost.dataset_id}</span><span className={`truth-ground-truth ${classificationClass(activePost.ground_truth_label)}`}>Dataset ground truth · {activePost.ground_truth_label || "Not available"}</span><span className={`prediction-tag ${classificationClass(activePost.prediction)}`}>C2 prediction · {activePost.prediction || "Not available"}</span></div>
          <nav className="investigation-tabs" aria-label="Investigation sections">
            <button type="button" className={activeTab === "overview" ? "investigation-tab active" : "investigation-tab"} onClick={() => setActiveTab("overview")}>Overview</button>
            <button type="button" className={activeTab === "evidence" ? "investigation-tab active" : "investigation-tab"} onClick={() => setActiveTab("evidence")}>Evidence {analysis?.evidence.length ? <span>{analysis.evidence.length}</span> : null}</button>
            <button type="button" className={activeTab === "chat" ? "investigation-tab active" : "investigation-tab"} onClick={() => setActiveTab("chat")}><MessageCircle size={15} /> Ask AI about this post</button>
          </nav>

          <div className="investigation-body">
            {activeTab === "overview" && <div className="investigation-overview">
              <article className="investigation-post panel"><div className="investigation-section-title"><span><FileText size={16} /></span><div><small>POST INFORMATION</small><h3>Original dataset post</h3></div></div>
                {currentImage && <img className="investigation-image" src={currentImage} alt={`Media attached to ${postTitle(activePost)}`} />}
                <p className="investigation-fulltext">{activePost.content}</p>
                <dl className="post-details-grid"><div><dt>Source / publisher</dt><dd>{field(activePost, ["publisher", "source", "source_name", "author"]) || "Not available"}</dd></div><div><dt>Published</dt><dd>{dateValue(activePost) || "Not available"}</dd></div><div><dt>Dataset</dt><dd>{selectedDataset?.name || activePost.dataset_id}</dd></div><div><dt>Dataset ground truth</dt><dd>{activePost.ground_truth_label || "Not available"}</dd></div><div><dt>C2 prediction</dt><dd>{activePost.prediction || "Not available"}</dd></div></dl>
                <div className="baseline-explanation"><small>BASELINE EXPLANATION</small><p>{currentBaseline || "Not available"}</p></div>
                {safeHttpUrl(activePost.source_url || undefined) && <a className="source-link" href={safeHttpUrl(activePost.source_url || undefined)} target="_blank" rel="noreferrer">Open submitted source <ArrowRight size={14} /></a>}
              </article>

              <article className="investigation-result panel"><div className="investigation-section-title"><span><ShieldCheck size={16} /></span><div><small>BASIC EXPLANATION</small><h3>C3 evidence-grounded finding</h3></div></div>
                {analysisLoading ? <LoadingState label="Retrieving evidence and preparing this investigation" /> : analysisError ? <div><ErrorState message={analysisError} retry={() => { setActivePost({ ...activePost }); }} /><button type="button" className="button button-outline retry-analysis" onClick={() => { setAnalysisError(null); setActivePost({ ...activePost }); }}>Try investigation again</button></div> : analysis ? <>
                  <span className={`analysis-outcome ${analysis.abstained ? "outcome-abstained" : "outcome-supported"}`}>{analysis.abstained ? <><CircleAlert size={14} /> System abstained</> : <><ShieldCheck size={14} /> Explanation returned</>}</span>
                  <p className="analysis-explanation">{analysis.explanation || "Not available"}</p>
                  {analysis.warnings.length > 0 && <ul className="analysis-warnings">{analysis.warnings.map((warning, index) => <li key={`${warning}-${index}`}>{warning}</li>)}</ul>}
                  <small className="analysis-id">Analysis saved · {analysis.analysis_id}</small>
                </> : <InfoState title="Explanation unavailable">No analysis response has been returned for this post.</InfoState>}
                <div className="xai-block"><div className="xai-heading"><span><Filter size={15} /></span><div><small>MODEL INTERPRETABILITY</small><h4>XAI explanation</h4></div></div>{xai ? <pre className="xai-payload">{typeof xai === "string" ? xai : JSON.stringify(xai, null, 2)}</pre> : <p className="xai-unavailable">XAI explanation is not available for this post.</p>}</div>
              </article>
            </div>}

            {activeTab === "evidence" && <div className="investigation-evidence"><div className="evidence-intro"><h3>Retrieved evidence</h3><p>These records were returned for this analysis. Similarity measures retrieval relevance and is not a truth score.</p></div>{analysisLoading ? <LoadingState label="Retrieving evidence" /> : analysisError ? <ErrorState message={analysisError} retry={() => setActivePost({ ...activePost })} /> : analysis?.evidence.length ? <div className="evidence-list">{analysis.evidence.map((record, index) => <EvidenceCard key={record.evidence_id} evidence={record} rank={index + 1} />)}</div> : <InfoState title="No evidence records returned">The API has not returned evidence for this post yet.</InfoState>}
              {analysis?.grounded_generation?.claims.length ? <section className="investigation-claims"><h3>Claim checks</h3>{analysis.grounded_generation.claims.map((claim, index) => <article className="investigation-claim" key={`${claim.claim}-${index}`}><span className={`claim-status claim-${claim.support_status}`}>{claimLabel(claim.support_status)}</span><p>{claim.claim}</p><small>{claim.reason}</small></article>)}</section> : null}
            </div>}

            {activeTab === "chat" && <PostChatPanel post={activePost} onRate={(target) => setFeedbackTarget({ contentId: activePost.content_id, analysisId: analysis?.analysis_id, ...target })} />}
          </div>
          <footer className="investigation-footer"><span><ShieldCheck size={14} /> Labels, predictions, and evidence findings are shown separately.</span><button type="button" className="button button-outline" onClick={closePost}>Close investigation</button></footer>
        </section>
      </div>}

      {feedbackTarget && <FeedbackDialog target={feedbackTarget} onClose={() => setFeedbackTarget(null)} />}
    </div>
  );
}
