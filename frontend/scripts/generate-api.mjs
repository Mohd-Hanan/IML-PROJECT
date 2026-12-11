import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import openapiTS, { astToString } from "openapi-typescript";

const root = fileURLToPath(new URL("../../", import.meta.url));
const schema = JSON.parse(
  execFileSync(
    process.env.PYTHON || ".venv/bin/python",
    [
      "-c",
      "import json; from backend.app import app; print(json.dumps(app.openapi()))",
    ],
    { cwd: root, encoding: "utf8" },
  ),
);
// The multipart config is a JSON-encoded string. Expose its embedded schema as a TS type.
schema.components.schemas.AnalysisConfig =
  schema.paths["/api/analyze"].post.requestBody.content[
    "multipart/form-data"
  ].schema.properties.config.contentSchema;
const output = astToString(await openapiTS(schema));
writeFileSync(
  new URL("../lib/schema.d.ts", import.meta.url),
  "// Generated from FastAPI OpenAPI. Run npm run generate:api to refresh.\n" +
    output,
);
