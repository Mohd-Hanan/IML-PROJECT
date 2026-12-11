import type { Analysis, Report } from "./api";

export function requestMessage(path: string, status?: number): string {
  if (status === 413)
    return "The CSV exceeds the upload limit. Use up to 4 MB, 10,000 rows and 128 columns.";
  if (status === 422 && path.startsWith("/validate"))
    return "Check that the CSV has valid headers and rows, and review the column mapping.";
  if (status === 422 && path === "/predict")
    return "Check the customer values and try again.";
  if (path === "/sample")
    return "The sample dataset could not be loaded. Try again or upload a CSV.";
  if (path === "/export") return "The CSV could not be downloaded. Try again.";
  if (path.startsWith("/validate"))
    return "The CSV could not be validated. Try again.";
  if (path === "/predict")
    return "The prediction could not be completed. Try again.";
  return "The segments could not be analyzed. Try again.";
}

export function excludedColumns(report: Report) {
  return Object.entries(report.columns).flatMap(([name, stats]) => {
    if (report.features.includes(name)) return [];
    const reason = stats.is_id
      ? "identifier"
      : stats.unique < 2
        ? "empty or constant"
        : stats.dtype === "categorical" && stats.unique > 2
          ? "more than two categories"
          : "not selected";
    return [{ name, reason }];
  });
}

export function plotAxes(
  result: Pick<Analysis, "features" | "pca_explained_variance">,
) {
  if (result.features.length === 2) return result.features;
  return [0, 1].map(
    (i) =>
      `PC${i + 1} (${((result.pca_explained_variance[i] ?? 0) * 100).toFixed(1)}% variance)`,
  );
}

export function initialCustomer(bundle: Analysis["model_bundle"]) {
  return Object.fromEntries(
    bundle.features.map((feature) => {
      const [low, high] = bundle.feature_ranges[feature];
      return [
        feature,
        String(bundle.categories[feature]?.[0] ?? low / 2 + high / 2),
      ];
    }),
  );
}

export function customerValues(
  bundle: Analysis["model_bundle"],
  fields: Record<string, string>,
) {
  return Object.fromEntries(
    bundle.features.map((feature) => [
      feature,
      bundle.categories[feature] ? fields[feature] : Number(fields[feature]),
    ]),
  );
}
