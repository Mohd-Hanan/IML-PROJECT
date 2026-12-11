"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, type Analysis, type Prediction } from "@/lib/api";
import { initialCustomer, customerValues } from "@/lib/presentation";
import { useSession } from "@/lib/session";

export default function Predict() {
  const { analysis } = useSession();
  const bundle = analysis.data?.model_bundle;
  return (
    <>
      <header>
        <h1>Predict a segment</h1>
        <p>Enter a customer profile to see which fitted segment is closest.</p>
      </header>
      {analysis.loading && <p role="status">Preparing the model…</p>}
      {analysis.error && <p role="alert">{analysis.error}</p>}
      {bundle ? (
        <CustomerForm key={JSON.stringify(bundle)} bundle={bundle} />
      ) : (
        !analysis.loading && (
          <section className="panel empty">
            <h2>Start with segmentation results</h2>
            <p>
              Choose a dataset and run an analysis to create a model for
              prediction.
            </p>
            <Link className="button" href="/dataset">
              Open dataset
            </Link>
          </section>
        )
      )}
    </>
  );
}

function CustomerForm({ bundle }: { bundle: Analysis["model_bundle"] }) {
  const [fields, setFields] = useState(() => initialCustomer(bundle));
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);

  function update(feature: string, value: string) {
    pending.current?.abort();
    setBusy(false);
    setPrediction(null);
    setError("");
    setFields((current) => ({ ...current, [feature]: value }));
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setError("");
    setPrediction(null);
    try {
      const result = await api.predict(
        bundle,
        customerValues(bundle, fields),
        controller.signal,
      );
      if (!controller.signal.aborted) setPrediction(result);
    } catch {
      if (!controller.signal.aborted)
        setError("Prediction failed. Check the customer values and try again.");
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <>
      <form className="panel" onSubmit={submit} aria-busy={busy}>
        <h2>Customer features</h2>
        <div className="prediction-fields">
          {bundle.features.map((feature, index) => {
            const id = `feature-${index}`;
            const [low, high] = bundle.feature_ranges[feature];
            const categories = bundle.categories[feature];
            const value = Number(fields[feature]);
            if (categories)
              return (
                <div key={feature}>
                  <label htmlFor={id}>{feature}</label>
                  <select
                    id={id}
                    value={fields[feature]}
                    onChange={(e) => update(feature, e.target.value)}
                  >
                    {categories.map((category) => (
                      <option key={category}>{category}</option>
                    ))}
                  </select>
                </div>
              );
            return (
              <div key={feature}>
                <label htmlFor={id}>{feature}</label>
                <input
                  id={id}
                  type="number"
                  required
                  step="any"
                  value={fields[feature]}
                  onChange={(e) => update(feature, e.target.value)}
                  aria-describedby={id + "-range"}
                />
                <label htmlFor={id + "-slider"} className="sr-only">
                  {feature} slider
                </label>
                <input
                  id={id + "-slider"}
                  type="range"
                  min={low}
                  max={high}
                  step="any"
                  disabled={low === high}
                  value={Math.min(high, Math.max(low, value))}
                  onChange={(e) => update(feature, e.target.value)}
                  aria-describedby={id + "-range"}
                />
                <p id={id + "-range"}>
                  Training range {low} to {high}
                </p>
                {fields[feature] && (value < low || value > high) && (
                  <p className="notice" role="status">
                    This value is outside the training range.
                  </p>
                )}
              </div>
            );
          })}
        </div>
        <button className="button" disabled={busy}>
          {busy ? "Predicting…" : "Predict segment"}
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
      {prediction && (
        <section className="panel" aria-label="Prediction result">
          <h2 role="status">
            {prediction.persona} · Cluster {prediction.cluster}
          </h2>
          <p>
            <strong>Separation score {prediction.separation.toFixed(3)}</strong>
          </p>
          <p>
            Measures the gap between the closest and second-closest clusters.
            This is not a probability.
          </p>
          {prediction.warnings.map((warning) => (
            <p className="notice" key={warning}>
              {warning}
            </p>
          ))}
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Cluster</th>
                  <th scope="col">Distance</th>
                </tr>
              </thead>
              <tbody>
                {prediction.distances.map((distance, index) => (
                  <tr key={index}>
                    <th scope="row">
                      {index} · {bundle.personas[index]}
                    </th>
                    <td>{distance.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
