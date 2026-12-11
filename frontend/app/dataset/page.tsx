"use client";

import { useRef } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Database, FileSpreadsheet, Upload } from "lucide-react";
import { excludedColumns } from "@/lib/presentation";
import { roles } from "@/lib/api";
import { useSession } from "@/lib/session";

export default function Dataset() {
  const s = useSession(),
    router = useRouter();
  const input = useRef<HTMLInputElement>(null);
  const selected = s.selection;
  const report = s.validation.data ?? selected?.profile;
  const excluded = report ? excludedColumns(report) : [];
  return (
    <>
      <div className="crumb">
        Workspace <span>/</span> Dataset
      </div>
      <header>
        <h1>Dataset</h1>
        <p>
          Load customer records and choose the features that define your
          segments.
        </p>
      </header>
      <section className="upload panel">
        <div className="iconbox">
          <FileSpreadsheet />
        </div>
        <div>
          <h2>{selected?.file.name ?? "Choose a customer dataset"}</h2>
          <p>CSV format · Up to 4 MB and 10,000 rows</p>
        </div>
        <div className="actions">
          <input
            hidden
            ref={input}
            type="file"
            accept=".csv,text/csv"
            aria-label="Customer CSV"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void s.ingest(file);
              e.target.value = "";
            }}
          />
          <button className="button" onClick={() => input.current?.click()}>
            <Upload size={16} />
            Upload CSV
          </button>
          <button className="secondary" onClick={() => void s.ingest()}>
            <Database size={16} />
            Use sample dataset
          </button>
        </div>
      </section>
      {s.intake.loading && <p role="status">Loading and validating the CSV…</p>}
      {s.intake.error && <p role="alert">{s.intake.error}</p>}
      {selected && report && (
        <>
          <div className="stats">
            {[
              ["Source rows", report.row_count],
              ["Usable rows", report.usable_rows],
              ["Columns", Object.keys(report.columns).length],
              ["Duplicate rows", report.duplicate_rows],
            ].map(([label, value]) => (
              <div className="panel" key={label}>
                <small>{label}</small>
                <strong>{value.toLocaleString()}</strong>
              </div>
            ))}
          </div>
          <section className="panel">
            <h2>Column mapping</h2>
            <p>
              Match each role to a CSV column. Include at least two numeric
              features.
            </p>
            <div className="mapping">
              {roles.map((role) => (
                <div key={role}>
                  <label htmlFor={role}>{role}</label>
                  <select
                    id={role}
                    value={selected.mapping[role] ?? ""}
                    onChange={(e) => s.edit(role, e.target.value)}
                  >
                    <option value="">Choose a column</option>
                    {Object.entries(report.columns)
                      .filter(([, c]) => !c.is_id)
                      .map(([name]) => (
                        <option
                          key={name}
                          disabled={roles.some(
                            (r) => r !== role && selected.mapping[r] === name,
                          )}
                        >
                          {name}
                        </option>
                      ))}
                  </select>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={selected.enabled[role]}
                      onChange={(e) => s.edit(role, e.target.checked)}
                    />
                    Include {role}
                  </label>
                </div>
              ))}
            </div>
            {s.validation.loading && (
              <p role="status">Checking selected features…</p>
            )}
            {s.validation.error && (
              <div className="notice">
                <p role="alert">{s.validation.error}</p>
                <button className="secondary" onClick={s.validation.retry}>
                  Try again
                </button>
              </div>
            )}
            {report.row_count > 2000 && (
              <p className="notice">
                Analysis can take up to a minute for datasets above 2,000 rows.
              </p>
            )}
            <button
              className="button"
              disabled={!s.ready}
              onClick={() => {
                s.setRun(true);
                router.push("/results");
              }}
            >
              View results <ArrowRight size={16} />
            </button>
          </section>
          <section className="panel">
            <h2>Validation issues</h2>
            {report.issues.length ? (
              <ul>
                {report.issues.map((issue) => (
                  <li key={issue}>{issue}</li>
                ))}
              </ul>
            ) : (
              <p>No issues found.</p>
            )}
          </section>
          <section className="panel">
            <h2>Column statistics</h2>
            {excluded.length > 0 && (
              <ul aria-label="Excluded columns">
                {excluded.map(({ name, reason }) => (
                  <li key={name}>
                    Excluded: {name} ({reason})
                  </li>
                ))}
              </ul>
            )}
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "Column",
                      "Type",
                      "Unique",
                      "Missing",
                      "Invalid numeric",
                      "Outliers",
                    ].map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.columns).map(([name, c]) => (
                    <tr key={name}>
                      <th>{name}</th>
                      <td>{c.is_id ? "Identifier" : c.dtype}</td>
                      <td>{c.unique}</td>
                      <td>{c.missing}</td>
                      <td>{c.invalid_numeric}</td>
                      <td>{c.outliers}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <section className="panel">
            <h2>Data preview</h2>
            <p>First {report.preview.length} source rows</p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {Object.keys(report.columns).map((c) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {report.preview.map((r, i) => (
                    <tr key={i}>
                      {Object.keys(report.columns).map((c) => (
                        <td key={c}>{r[c] ?? "—"}</td>
                      ))}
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
