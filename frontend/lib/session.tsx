"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  api,
  roles,
  type Mapping,
  type Role,
  type Config,
  type Report,
} from "./api";

type Selection = {
  file: File;
  profile: Report;
  mapping: Mapping;
  enabled: Record<Role, boolean>;
};
type Loader<T> = (signal: AbortSignal) => Promise<T>;
const message = (e: unknown) =>
  e instanceof Error ? e.message : "The request failed.";

function useRequest<T>(load: Loader<T> | null, delay = 0) {
  const [attempt, setAttempt] = useState(0);
  const [settled, setSettled] = useState<{
    load: Loader<T>;
    attempt: number;
    data?: T;
    error?: string;
  } | null>(null);
  useEffect(() => {
    if (!load) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const data = await load(controller.signal);
        if (!controller.signal.aborted) setSettled({ load, attempt, data });
      } catch (e) {
        if (!controller.signal.aborted)
          setSettled({ load, attempt, error: message(e) });
      }
    }, delay);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [load, delay, attempt]);
  const current =
    settled?.load === load && settled?.attempt === attempt ? settled : null;
  return {
    data: current?.data,
    error: current?.error,
    retry: () => setAttempt((previous) => previous + 1),
    loading: !!load && !current,
  };
}

function useWorkspace() {
  const [selection, setSelection] = useState<Selection | null>(null);
  const [intake, setIntake] = useState({ loading: false, error: "" });
  const current = useRef<AbortController | null>(null);
  const [choice, setChoice] = useState<number | null>(null);
  const [run, setRun] = useState(false);
  const ingest = useCallback(async (upload?: File) => {
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    setSelection(null);
    setChoice(null);
    setRun(false);
    setIntake({ loading: true, error: "" });
    try {
      const file = upload ?? (await api.sample(controller.signal));
      const profile = await api.validate(file, controller.signal);
      if (controller.signal.aborted) return;
      const mapping = Object.fromEntries(
        roles.map((r) => [r, profile.suggested_mapping[r] ?? null]),
      ) as Mapping;
      setSelection({
        file,
        profile,
        mapping,
        enabled: { income: true, spending: true, age: false, gender: false },
      });
      setIntake({ loading: false, error: "" });
    } catch (e) {
      if (!controller.signal.aborted)
        setIntake({ loading: false, error: message(e) });
    }
  }, []);
  const edit = (role: Role, value: string | boolean) => {
    setRun(false);
    setChoice(null);
    setSelection((old) =>
      !old
        ? null
        : typeof value === "boolean"
          ? { ...old, enabled: { ...old.enabled, [role]: value } }
          : { ...old, mapping: { ...old.mapping, [role]: value || null } },
    );
  };
  const config = useMemo<Config | null>(() => {
    if (!selection) return null;
    const { mapping, enabled } = selection;
    const selected = roles.filter((r) => enabled[r]);
    const features = selected.flatMap((r) => (mapping[r] ? [mapping[r]!] : []));
    if (
      features.length !== selected.length ||
      selected.filter((r) => r !== "gender").length < 2
    )
      return null;
    return {
      features,
      categorical_columns:
        enabled.gender && mapping.gender ? [mapping.gender] : [],
      mapping,
    };
  }, [selection]);
  const validate = useMemo(
    () =>
      selection && config
        ? (signal: AbortSignal) => api.validate(selection.file, signal, config)
        : null,
    [selection, config],
  );
  const validation = useRequest(validate);
  const ready =
    !!config &&
    !!validation.data?.valid &&
    config.features.every((feature) =>
      validation.data?.features.includes(feature),
    );
  const loadSweep = useMemo(
    () =>
      run && selection && config && ready
        ? (signal: AbortSignal) => api.sweep(selection.file, config, signal)
        : null,
    [run, selection, config, ready],
  );
  const sweep = useRequest(loadSweep);
  const k = choice ?? sweep.data?.k_recommended;
  const loadAnalysis = useMemo(
    () =>
      selection && config && sweep.data && k
        ? (signal: AbortSignal) =>
            api.analyze(selection.file, { ...config, k }, signal)
        : null,
    [selection, config, sweep.data, k],
  );
  const analysis = useRequest(loadAnalysis, 300);
  return {
    selection,
    ready,
    config,
    ingest,
    intake,
    edit,
    validation,
    sweep,
    k,
    setChoice,
    analysis,
    run,
    setRun,
  };
}

const Context = createContext<ReturnType<typeof useWorkspace> | null>(null);
export function Session({ children }: { children: ReactNode }) {
  const value = useWorkspace();
  return <Context.Provider value={value}>{children}</Context.Provider>;
}
export function useSession() {
  const session = useContext(Context);
  if (!session) throw new Error("Workspace provider missing");
  return session;
}
