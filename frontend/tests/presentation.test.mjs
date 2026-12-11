import assert from "node:assert/strict";
import test from "node:test";
import {
  customerValues,
  excludedColumns,
  initialCustomer,
  plotAxes,
  requestMessage,
} from "../lib/presentation.ts";

const bundle = {
  features: ["Income", "Gender", "Age"],
  feature_ranges: { Income: [10, 110], Gender: [0, 1], Age: [25, 25] },
  categories: { Gender: ["female", "male"] },
};

test("prediction starts inside each training range and preserves categorical labels", () => {
  assert.deepEqual(initialCustomer(bundle), {
    Income: "60",
    Gender: "female",
    Age: "25",
  });
  assert.deepEqual(
    customerValues(bundle, { Income: "120", Gender: "male", Age: "25" }),
    { Income: 120, Gender: "male", Age: 25 },
  );
});

test("scatter labels use source headers or the explained variance of each component", () => {
  assert.deepEqual(
    plotAxes({ features: ["Earnings", "Spend"], pca_explained_variance: [] }),
    ["Earnings", "Spend"],
  );
  assert.deepEqual(
    plotAxes({
      features: bundle.features,
      pca_explained_variance: [0.51, 0.29],
    }),
    ["PC1 (51.0% variance)", "PC2 (29.0% variance)"],
  );
});

test("excluded columns distinguish identifiers, constants, category counts and selection", () => {
  const report = {
    features: ["Income"],
    columns: {
      CustomerID: { is_id: true, unique: 100 },
      Empty: { unique: 0 },
      Region: { dtype: "categorical", unique: 4 },
      Age: { dtype: "numeric", unique: 30 },
      Income: { dtype: "numeric", unique: 90 },
    },
  };
  assert.deepEqual(excludedColumns(report), [
    { name: "CustomerID", reason: "identifier" },
    { name: "Empty", reason: "empty or constant" },
    { name: "Region", reason: "more than two categories" },
    { name: "Age", reason: "not selected" },
  ]);
});

test("request failures give task-specific recovery messages", () => {
  assert.match(requestMessage("/validate?features=Age", 413), /upload limit/);
  assert.match(requestMessage("/predict", 422), /customer values/);
  assert.match(requestMessage("/export", 500), /downloaded/);
});
