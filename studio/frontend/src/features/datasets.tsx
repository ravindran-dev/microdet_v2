import { useEffect, useState } from "react";
import { Empty, ErrorPanel, Field, PageHeader, Panel } from "../components.tsx";
import { request } from "../lib/api.ts";
import { useStudio } from "../state.ts";
import { JobRunner } from "./jobs.tsx";

interface Summary { names: string[]; split: string; splits: Record<string, { images: number; annotations: number }>; histogram: { name: string; count: number }[] }

export function Datasets() {
  const { overview } = useStudio();
  const [path, setPath] = useState("");
  const [query, setQuery] = useState<{ path: string; split: string } | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [index, setIndex] = useState(0);
  const [image, setImage] = useState("");
  const [error, setError] = useState("");
  const params = query ? `path=${encodeURIComponent(query.path)}&split=${query.split}` : "";

  useEffect(() => {
    if (!query) return;
    setError("");
    request(`/api/v1/dataset?${params}`).then((r) => r.json()).then(setSummary).catch((e) => { setSummary(null); setError(e.message); });
  }, [query]);
  useEffect(() => {
    setImage("");
    if (!summary || !query || summary.split !== query.split) return;
    let url = "";
    let live = true;
    request(`/api/v1/dataset/preview?${params}&index=${index}`).then((r) => r.blob())
      .then((b) => { if (live) setImage((url = URL.createObjectURL(b))); }).catch((e) => setError(e.message));
    return () => { live = false; if (url) URL.revokeObjectURL(url); };
  }, [summary, index]);

  if (overview && !overview.tools) return <Empty>Dataset browsing is disabled for remote access.</Empty>;
  const total = summary?.splits[summary.split]?.images ?? 0;
  const max = Math.max(1, ...(summary?.histogram.map((h) => h.count) ?? []));
  return (
    <>
      <PageHeader title="Datasets" about="Inspect, validate and split local datasets." />
      <Panel title="Inspect a dataset">
        <form className="bar" onSubmit={(e) => { e.preventDefault(); setIndex(0); setQuery({ path, split: "train" }); }}>
          <input aria-label="Dataset YAML inside the workspace" placeholder="configs/datasets/drone_person.yaml" value={path} onChange={(e) => setPath(e.target.value)} required />
          <button className="primary">Open</button>
        </form>
        {error && <ErrorPanel message={error} />}
        {!summary ? <Empty>Choose a dataset description file. Source data is never changed.</Empty> : (
          <>
            <div className="table-scroll"><table>
              <thead><tr><th scope="col">Split</th><th scope="col">Images</th><th scope="col">Boxes</th></tr></thead>
              <tbody>{Object.entries(summary.splits).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.images}</td><td>{v.annotations}</td></tr>)}</tbody>
            </table></div>
            <Field label="Split to browse">{(id) => <select id={id} value={query!.split} onChange={(e) => { setIndex(0); setQuery({ ...query!, split: e.target.value }); }}>{Object.keys(summary.splits).map((s) => <option key={s}>{s}</option>)}</select>}</Field>
            <h3>Boxes per class ({summary.split})</h3>
            <div className="histogram">{summary.histogram.map((h) => <div key={h.name}><span>{h.name}</span><meter min={0} max={max} value={h.count} aria-label={h.name} /><span className="mono">{h.count}</span></div>)}</div>
            <h3>Annotation preview</h3>
            <div className="bar">
              <button type="button" disabled={index <= 0} onClick={() => setIndex(index - 1)}>Previous</button>
              <span className="mono">image {total ? index + 1 : 0} of {total}</span>
              <button type="button" disabled={index >= total - 1} onClick={() => setIndex(index + 1)}>Next</button>
            </div>
            {image ? <img className="preview" src={image} alt={`Annotated dataset image ${index + 1}`} /> : <div className="skeleton" />}
          </>
        )}
      </Panel>
      <Panel title="Validate files, boxes and duplicates"><JobRunner type="dataset_validate" prefill={{ data: query?.path ?? "" }} /></Panel>
      <Panel title="Create a leakage-aware split"><JobRunner type="dataset_split" /></Panel>
    </>
  );
}
