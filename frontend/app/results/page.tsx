"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Download, ScatterChart as ScatterIcon } from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ScatterChart,
  Scatter,
} from "recharts";
import { api, type Sweep } from "@/lib/api";
import { useSession } from "@/lib/session";

const colors = [
  "#66FCF1",
  "#ffbb78",
  "#a9a3ff",
  "#e98fb1",
  "#91d596",
  "#f0d576",
  "#85b9fd",
  "#e4926c",
  "#b3d4cf",
  "#c6a6ce",
];
const tip = {
  background: "#1F2833",
  border: "1px solid #45A29E",
  color: "#fff",
};
function Curve({
  data,
  metric,
}: {
  data: Sweep["k_sweep"];
  metric: "inertia" | "silhouette";
}) {
  return (
    <div className="panel chart">
      <h3>{metric === "inertia" ? "Elbow curve" : "Silhouette by k"}</h3>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart
          data={data}
          margin={{ top: 12, right: 16, bottom: 16, left: 0 }}
        >
          <CartesianGrid strokeDasharray="3 5" stroke="#34414a" />
          <XAxis
            dataKey="k"
            label={{
              value: "Cluster count (k)",
              position: "insideBottom",
              offset: -14,
            }}
          />
          <YAxis width={48} domain={["auto", "auto"]} />
          <Tooltip contentStyle={tip} />
          <Line
            type="linear"
            dataKey={metric}
            stroke={metric === "inertia" ? colors[0] : colors[1]}
            strokeWidth={2}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
export default function Results() {
  const s = useSession(),
    sweep = s.sweep.data,
    result = s.analysis.data;
  const [download, setDownload] = useState({ busy: false, error: "" });
  const downloadRequest = useRef<AbortController | null>(null);
  useEffect(() => () => downloadRequest.current?.abort(), [s.config, s.k]);
  async function exportRows() {
    if (!s.selection || !s.config || !result) return;
    const abort = new AbortController();
    downloadRequest.current = abort;
    setDownload({ busy: true, error: "" });
    try {
      const blob = await api.download(
        s.selection.file,
        { ...s.config, k: result.k },
        abort.signal,
      );
      if (abort.signal.aborted) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "segments.csv";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setDownload({ busy: false, error: "" });
    } catch (e) {
      setDownload({
        busy: false,
        error: abort.signal.aborted
          ? ""
          : e instanceof Error
            ? e.message
            : "Download failed.",
      });
    }
  }
  return (
    <>
      <div className="crumb">
        Workspace <span>/</span> Results
      </div>
      <header>
        <h1>Segmentation results</h1>
        <p>
          {s.selection?.file.name ??
            "Explore the groups in your customer dataset."}
        </p>
      </header>
      {!s.run && (
        <div className="panel empty">
          <ScatterIcon />
          <h2>
            {s.selection
              ? "Review your feature selection"
              : "Start with a dataset"}
          </h2>
          <p>
            Choose your columns on the Dataset page, then select View results.
          </p>
          <Link className="button" href="/dataset">
            Open dataset
          </Link>
        </div>
      )}
      {s.run && (s.selection?.profile.row_count ?? 0) > 2000 && (
        <p className="notice">
          Analysis can take up to a minute for datasets above 2,000 rows.
        </p>
      )}
      {s.sweep.loading && <p role="status">Comparing cluster counts…</p>}
      {s.sweep.error && <p role="alert">{s.sweep.error}</p>}
      {sweep && (
        <>
          <section className="panel">
            <div className="spread">
              <h2>Cluster count</h2>
              <span className="badge">
                Recommended k = {sweep.k_recommended}
              </span>
            </div>
            <label htmlFor="k">
              Selected k <strong>{s.k}</strong>
            </label>
            <input
              id="k"
              type="range"
              min={2}
              max={sweep.k_sweep.at(-1)?.k ?? 10}
              value={s.k}
              onChange={(e) => s.setChoice(Number(e.target.value))}
            />
            <p>
              Nearby k values may be near-ties on silhouette. Choose the k whose
              personas are most useful for your dataset.
            </p>
          </section>
          <div className="tiles">
            <Curve data={sweep.k_sweep} metric="inertia" />
            <Curve data={sweep.k_sweep} metric="silhouette" />
          </div>
          <div className="tiles metrics">
            <div className="panel">
              <small>Silhouette score · k={s.k}</small>
              <strong>{result?.metrics.silhouette.toFixed(3) ?? "…"}</strong>
              <p>
                How well separated the clusters are (−1 to 1, higher is better).
              </p>
            </div>
            <div className="panel">
              <small>
                Seed stability · recommended k={sweep.k_recommended}
              </small>
              <strong>
                {sweep.stability.silhouette_mean.toFixed(3)} ±{" "}
                {sweep.stability.silhouette_std.toFixed(3)}
              </strong>
              <p>Mean silhouette ± standard deviation across 10 seeds.</p>
            </div>
          </div>
        </>
      )}
      {s.analysis.loading && <p role="status">Fitting customer segments…</p>}
      {s.analysis.error && <p role="alert">{s.analysis.error}</p>}
      {Array.from(
        new Set([...(sweep?.warnings ?? []), ...(result?.warnings ?? [])]),
      ).map((w) => (
        <p className="notice" key={w}>
          {w}
        </p>
      ))}
      {result && (
        <>
          <section className="panel chart">
            <h2>Customer projection</h2>
            <p>
              PCA view of {result.points.length.toLocaleString()} customers,
              colored by segment.
            </p>
            <ResponsiveContainer width="100%" height={310}>
              <ScatterChart
                margin={{ top: 18, left: 0, right: 24, bottom: 16 }}
              >
                <CartesianGrid stroke="#34414a" strokeDasharray="3 5" />
                <XAxis
                  type="number"
                  dataKey="pc1"
                  name="PC1"
                  label={{
                    value: "PC1",
                    position: "insideBottom",
                    offset: -12,
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="pc2"
                  name="PC2"
                  label={{ value: "PC2", angle: -90, position: "insideLeft" }}
                />
                <Tooltip contentStyle={tip} />
                {result.clusters.map((c) => (
                  <Scatter
                    key={c.id}
                    name={c.persona}
                    data={result.points.filter((p) => p.cluster === c.id)}
                    fill={colors[c.id]}
                    isAnimationActive={false}
                  />
                ))}
              </ScatterChart>
            </ResponsiveContainer>
          </section>
          <section className="panel">
            <div className="spread">
              <h2>Cluster profiles</h2>
              <button
                className="secondary"
                disabled={download.busy}
                onClick={exportRows}
              >
                <Download size={16} />
                {download.busy ? "Exporting…" : "Download CSV"}
              </button>
            </div>
            {download.error && <p role="alert">{download.error}</p>}
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Persona</th>
                    <th>Customers</th>
                    <th>Share</th>
                    <th>Profile</th>
                  </tr>
                </thead>
                <tbody>
                  {result.clusters.map((c) => (
                    <tr key={c.id}>
                      <th>
                        <span
                          className="dot"
                          style={{ backgroundColor: colors[c.id] }}
                        />
                        {c.persona}
                      </th>
                      <td>{c.size}</td>
                      <td>{(100 * c.share).toFixed(1)}%</td>
                      <td>{c.description}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}
