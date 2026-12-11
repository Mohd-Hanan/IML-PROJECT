import type { components } from "./schema";

type Schemas = components["schemas"];
export type Report = Schemas["ValidationReport"];
export type Sweep = Schemas["SweepResult"];
export type Analysis = Schemas["AnalysisResult"];
export const roles = ["income", "spending", "age", "gender"] as const;
export type Role = (typeof roles)[number];
export type Mapping = Record<Role, string | null>;
type Options = Schemas["AnalysisConfig"];
export type Config = Pick<Options, "k"> & {
  [K in "features" | "categorical_columns" | "mapping"]-?: NonNullable<
    Options[K]
  >;
};

const base = (process.env.NEXT_PUBLIC_API_URL || "/api").replace(
  /\/$/,
  "",
);

async function request(path: string, options: RequestInit = {}) {
  const response = await fetch(base + path, { ...options, cache: "no-store" });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : `Request failed (${response.status}).`,
    );
  }
  return response;
}

function send(path: string, file: File, signal: AbortSignal, config?: Config) {
  const body = new FormData();
  body.set("file", file);
  if (config) body.set("config", JSON.stringify(config));
  return request(path, { method: "POST", body, signal });
}

export const api = {
  async sample(signal: AbortSignal) {
    const response = await request("/sample", { signal });
    return new File([await response.blob()], "default_dataset.csv", {
      type: "text/csv",
    });
  },
  async validate(
    file: File,
    signal: AbortSignal,
    config?: Config,
  ): Promise<Report> {
    const params = new URLSearchParams();
    if (config) params.set("mapping", JSON.stringify(config.mapping));
    config?.features.forEach((f) => params.append("features", f));
    config?.categorical_columns.forEach((f) =>
      params.append("categorical_columns", f),
    );
    return (await send("/validate?" + params, file, signal)).json();
  },
  async sweep(file: File, config: Config, signal: AbortSignal): Promise<Sweep> {
    return (await send("/sweep", file, signal, config)).json();
  },
  async analyze(
    file: File,
    config: Config,
    signal: AbortSignal,
  ): Promise<Analysis> {
    return (await send("/analyze", file, signal, config)).json();
  },
  async download(file: File, config: Config, signal: AbortSignal) {
    return (await send("/export", file, signal, config)).blob();
  },
};
