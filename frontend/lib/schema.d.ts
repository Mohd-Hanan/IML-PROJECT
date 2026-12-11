// Generated from FastAPI OpenAPI. Run npm run generate:api to refresh.
export interface paths {
    "/api/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Health
         * @description Report liveness without loading customer data or fitting a model.
         */
        get: operations["health_api_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/sample": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Sample Dataset */
        get: operations["sample_dataset_api_sample_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/validate": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Validate Upload
         * @description Validate a multipart CSV with optional repeated feature query parameters.
         */
        post: operations["validate_upload_api_validate_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/analyze": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Analyze Upload
         * @description Analyze a CSV using a JSON config supplied as a multipart text field.
         */
        post: operations["analyze_upload_api_analyze_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/sweep": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Sweep Upload
         * @description Recommend k and measure ten-seed stability at that k.
         */
        post: operations["sweep_upload_api_sweep_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/predict": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Predict */
        post: operations["predict_api_predict_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/export": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Export Upload */
        post: operations["export_upload_api_export_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /** AnalysisResult */
        AnalysisResult: {
            /** K */
            k: number;
            /** Features */
            features: string[];
            metrics: components["schemas"]["Metrics"];
            stability: components["schemas"]["Stability"] | null;
            /** K Sweep */
            k_sweep: components["schemas"]["Candidate"][];
            /** K Recommended */
            k_recommended: number | null;
            /** Points */
            points: components["schemas"]["Point"][];
            /** Clusters */
            clusters: components["schemas"]["Cluster"][];
            /** Pca Explained Variance */
            pca_explained_variance: number[];
            model_bundle: components["schemas"]["ModelBundle"];
            /** Categories */
            categories: {
                [key: string]: string[];
            };
            /** Warnings */
            warnings: string[];
        };
        /** Candidate */
        Candidate: {
            /** Inertia */
            inertia: number;
            /** Silhouette */
            silhouette: number;
            /** K */
            k: number;
        };
        /** Cluster */
        Cluster: {
            /** Id */
            id: number;
            /** Size */
            size: number;
            /** Share */
            share: number;
            /** Raw Centroid */
            raw_centroid: {
                [key: string]: number;
            };
            /** Z Score Centroid */
            z_score_centroid: {
                [key: string]: number;
            };
            /** Persona */
            persona: string;
            /** Description */
            description: string;
        };
        /** ColumnStats */
        ColumnStats: {
            /** Dtype */
            dtype: string;
            /** Missing */
            missing: number;
            /** Unique */
            unique: number;
            /** Invalid Numeric */
            invalid_numeric: number;
            /** Outliers */
            outliers: number;
            /** Is Id */
            is_id: boolean;
        };
        /** HTTPValidationError */
        HTTPValidationError: {
            /** Detail */
            detail?: components["schemas"]["ValidationError"][];
        };
        /** Metrics */
        Metrics: {
            /** Inertia */
            inertia: number;
            /** Silhouette */
            silhouette: number;
        };
        /** ModelBundle */
        ModelBundle: {
            /** Features */
            features: string[];
            /** Categories */
            categories: {
                [key: string]: string[];
            };
            /**
             * Scaler
             * @enum {string}
             */
            scaler: "standard" | "robust";
            /** Center */
            center: number[];
            /** Scale */
            scale: number[];
            /** Centroids */
            centroids: number[][];
            /** Personas */
            personas: string[];
            /** Feature Ranges */
            feature_ranges: {
                [key: string]: number[];
            };
        };
        /** Point */
        Point: {
            /** Pc1 */
            pc1: number;
            /** Pc2 */
            pc2: number;
            /** Cluster */
            cluster: number;
            /** Values */
            values: number[];
        };
        /** PredictionRequest */
        PredictionRequest: {
            model_bundle: components["schemas"]["ModelBundle"];
            /** Customer */
            customer: {
                [key: string]: unknown;
            };
        };
        /** PredictionResult */
        PredictionResult: {
            /** Cluster */
            cluster: number;
            /** Persona */
            persona: string;
            /** Distances */
            distances: number[];
            /** Separation */
            separation: number;
            /** Warnings */
            warnings: string[];
        };
        /** Stability */
        Stability: {
            /** Silhouette Mean */
            silhouette_mean: number;
            /** Silhouette Std */
            silhouette_std: number;
        };
        /** SweepResult */
        SweepResult: {
            /** K Sweep */
            k_sweep: components["schemas"]["Candidate"][];
            /** K Recommended */
            k_recommended: number;
            stability: components["schemas"]["Stability"];
            /** Warnings */
            warnings: string[];
        };
        /** ValidationError */
        ValidationError: {
            /** Location */
            loc: (string | number)[];
            /** Message */
            msg: string;
            /** Error Type */
            type: string;
            /** Input */
            input?: unknown;
            /** Context */
            ctx?: Record<string, never>;
        };
        /** ValidationReport */
        ValidationReport: {
            /** Valid */
            valid: boolean;
            /** Row Count */
            row_count: number;
            /** Columns */
            columns: {
                [key: string]: components["schemas"]["ColumnStats"];
            };
            /** Suggested Mapping */
            suggested_mapping: {
                [key: string]: string | null;
            };
            /** Issues */
            issues: string[];
            /** Features */
            features: string[];
            /** Usable Rows */
            usable_rows: number;
            /** Dropped Rows */
            dropped_rows: number;
            /** Imputed Values */
            imputed_values: number;
            /** Categories */
            categories: {
                [key: string]: string[];
            };
            /** Duplicate Rows */
            duplicate_rows: number;
            /** Outlier Rows */
            outlier_rows: number;
            /** Scaler Options */
            scaler_options: string[];
            /** Preview */
            preview: {
                [key: string]: string | null;
            }[];
        };
        /** AnalysisConfig */
        AnalysisConfig: {
            /** Features */
            features?: string[] | null;
            /** Categorical Columns */
            categorical_columns?: string[];
            /**
             * Missing
             * @default drop
             * @enum {string}
             */
            missing: "drop" | "median";
            /**
             * Scaler
             * @default standard
             * @enum {string}
             */
            scaler: "standard" | "robust";
            /**
             * Seed
             * @default 42
             */
            seed: number;
            /** K */
            k?: number | null;
            /**
             * Include Stability
             * @default false
             */
            include_stability: boolean;
            /** Mapping */
            mapping?: {
                [key: string]: string | null;
            } | null;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    health_api_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": {
                        [key: string]: string;
                    };
                };
            };
        };
    };
    sample_dataset_api_sample_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "text/csv": string;
                };
            };
        };
    };
    validate_upload_api_validate_post: {
        parameters: {
            query?: {
                features?: string[] | null;
                missing?: "drop" | "median";
                categorical_columns?: string[] | null;
                mapping?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": {
                    /** Format: binary */
                    file: string;
                };
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ValidationReport"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    analyze_upload_api_analyze_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": {
                    /** Format: binary */
                    file: string;
                    config: string;
                };
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AnalysisResult"];
                };
            };
        };
    };
    sweep_upload_api_sweep_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": {
                    /** Format: binary */
                    file: string;
                    config: string;
                };
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SweepResult"];
                };
            };
        };
    };
    predict_api_predict_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["PredictionRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["PredictionResult"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    export_upload_api_export_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": {
                    /** Format: binary */
                    file: string;
                    config: string;
                };
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "text/csv": string;
                };
            };
        };
    };
}
