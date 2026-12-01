import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { ArrowRight, CalendarDays, Check, Columns3, Database, FileUp, LoaderCircle, Newspaper, Rows3, UploadCloud } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { api, APIError } from "../api/client";
import type { DatasetPost, DatasetSummary, DatasetUploadResponse } from "../api/types";
import { PageIntro } from "../components/PageIntro";
import { ErrorState, LoadingState, SuccessNotice } from "../components/StatusMessage";

function columnsFrom(dataset: DatasetSummary, post?: DatasetPost): string[] {
  const provenance = dataset.provenance || {};
  const fromSample = post?.metadata?.original_fields;
  if (fromSample && typeof fromSample === "object" && !Array.isArray(fromSample)) {
    return Object.keys(fromSample as Record<string, unknown>);
  }
  const columns = provenance.columns || provenance.available_columns || provenance.original_columns;
  if (Array.isArray(columns)) return columns.filter((item): item is string => typeof item === "string");
  return [provenance.text_column, provenance.label_column].filter((item): item is string => typeof item === "string" && item.length > 0);
}

export function DatasetLibraryPage() {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [columns, setColumns] = useState<Record<string, string[]>>({});
  const [file, setFile] = useState<File | null>(null);
  const [uploadResult, setUploadResult] = useState<DatasetUploadResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  async function loadDatasets() {
    setLoading(true);
    setError(null);
    try {
      const rows = await api.listDatasets();
      setDatasets(rows);
      const samples = await Promise.all(rows.map(async (dataset) => {
        try {
          const first = await api.listDatasetPosts(dataset.dataset_id, 1, 0);
          return [dataset.dataset_id, columnsFrom(dataset, first.posts[0])] as const;
        } catch {
          return [dataset.dataset_id, columnsFrom(dataset)] as const;
        }
      }));
      setColumns(Object.fromEntries(samples));
    } catch (err) {
      setError(err instanceof APIError ? err.message : "Datasets could not be loaded.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { void loadDatasets(); }, []);

  function selectFile(next: File | null) {
    setFile(next);
    setUploadResult(null);
    setNotice(null);
    setError(null);
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    selectFile(event.target.files?.[0] || null);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    selectFile(event.dataTransfer.files?.[0] || null);
  }

  async function upload() {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Choose a CSV file to upload.");
      return;
    }
    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const result = await api.uploadDataset(file);
      setUploadResult(result);
      setNotice(`${result.content_count.toLocaleString()} posts registered. ${result.duplicate_rows} duplicate rows and ${result.skipped_rows} empty rows skipped.`);
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      await loadDatasets();
    } catch (err) {
      setError(err instanceof APIError ? err.message : "The CSV could not be uploaded.");
    } finally {
      setUploading(false);
    }
  }

  function openDataset(datasetId: string) {
    navigate(`/news?dataset=${encodeURIComponent(datasetId)}`);
  }

  return (
    <div className="page-stack workspace-page">
      <PageIntro
        eyebrow="TRUTHLENS · DATA WORKSPACE"
        title="Datasets"
        description="Bring in a CSV, review its registered fields, then open its posts in the investigation feed. Dataset labels remain separate from model predictions."
        actions={<span className="dataset-count-badge"><Database size={15} /> {datasets.length} datasets</span>}
      />

      <section className={`upload-dropzone ${dragActive ? "upload-dropzone-active" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragActive(true); }} onDragLeave={() => setDragActive(false)} onDrop={onDrop} aria-label="CSV upload area">
        <div className="upload-icon"><UploadCloud size={23} /></div>
        <div className="upload-copy">
          <h2>Upload a dataset</h2>
          <p>Drop a CSV here, or browse your files. UTF-8 · up to 20 MiB · up to 50,000 rows.</p>
          <p className="upload-columns-note">Accepted text columns: statement, text, content, post, claim, or article.</p>
        </div>
        <input ref={inputRef} id="dataset-csv-input" className="visually-hidden" type="file" accept=".csv,text/csv" onChange={onFileChange} aria-label="Choose CSV file" />
        <div className="upload-actions">
          <label className="button button-outline" htmlFor="dataset-csv-input">Browse files</label>
          <button className="button button-primary" type="button" disabled={!file || uploading} onClick={() => void upload()}>
            {uploading ? <><LoaderCircle size={16} className="spin" /> Uploading</> : <>Upload CSV <ArrowRight size={16} /> </>}
          </button>
        </div>
        {file && <div className="selected-file"><FileUp size={15} /><span>{file.name}</span><small>{(file.size / 1024).toFixed(1)} KB</small><button type="button" className="text-button" onClick={() => selectFile(null)} disabled={uploading}>Clear</button></div>}
        {uploading && <div className="upload-progress"><progress aria-label="Uploading CSV" /><span>Sending file and registering rows…</span></div>}
        {error && <ErrorState message={error} retry={() => void loadDatasets()} />}
        {notice && <SuccessNotice>{notice}</SuccessNotice>}
        {uploadResult && <button type="button" className="button button-primary upload-open-button" onClick={() => openDataset(uploadResult.dataset_id)}>Open {uploadResult.name} in News Feed <Newspaper size={16} /></button>}
      </section>

      <section className="dataset-library-section">
        <div className="section-heading dataset-section-heading"><div><div className="eyebrow">YOUR LIBRARY</div><h2>Registered datasets</h2><p>Open a dataset to browse and investigate its posts.</p></div><span className="soft-count">{datasets.length}</span></div>
        {loading ? <div className="panel"><LoadingState label="Loading registered datasets" /></div> : error && !datasets.length ? <div className="panel"><ErrorState message={error} retry={() => void loadDatasets()} /></div> : datasets.length ? (
          <div className="dataset-grid">
            {datasets.map((dataset) => {
              const availableColumns = columns[dataset.dataset_id] || columnsFrom(dataset);
              const hasPosts = dataset.content_count > 0;
              return (
                <article className="dataset-card" key={dataset.dataset_id}>
                  <div className="dataset-card-top"><span className="dataset-card-icon"><Database size={19} /></span><span className={`dataset-status ${hasPosts ? "dataset-status-ready" : "dataset-status-empty"}`}><i /> {hasPosts ? "Ready" : "Empty"}</span></div>
                  <h3>{dataset.name}</h3>
                  <p className="dataset-id">ID · {dataset.dataset_id}</p>
                  <div className="dataset-facts"><span><Rows3 size={15} /> {dataset.content_count.toLocaleString()} posts</span><span><CalendarDays size={15} /> {dataset.created_at ? new Date(dataset.created_at).toLocaleDateString() : "Date unavailable"}</span></div>
                  <div className="dataset-columns"><span><Columns3 size={14} /> Available columns</span>{availableColumns.length ? <div className="column-chips">{availableColumns.map((column) => <small key={column}>{column}</small>)}</div> : <small>Original row fields are included with each post.</small>}</div>
                  <div className="dataset-card-foot"><button type="button" className="button button-primary" onClick={() => openDataset(dataset.dataset_id)} disabled={!hasPosts}>Open News Feed <ArrowRight size={15} /></button><span><Check size={13} /> Registered</span></div>
                </article>
              );
            })}
          </div>
        ) : <div className="empty-library"><div className="upload-icon"><Database size={21} /></div><h3>No datasets yet</h3><p>Upload a CSV to create your first post collection.</p></div>}
      </section>
    </div>
  );
}
