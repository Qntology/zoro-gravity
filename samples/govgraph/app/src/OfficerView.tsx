import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useCallback, useEffect, useState } from "react";
import { DEFAULT_DOMAIN_CHOICES, type DomainProfile, type WorkspaceDomain } from "./domain";
import { DEFAULT_LANGUAGES, type LangCode, type LanguageDto, uiFor } from "./i18n";
import { IntakeView } from "./IntakeView";
import { ModelSettings } from "./ModelSettings";

interface Console {
  automation: boolean;
  engine: string;
  active: number;
  archived: number;
  graph_nodes: number;
  audit_count: number;
  audit_last: string[];
}

/** 담당자 심사 콘솔. 도메인을 바꾸면 교사(교육)·의료심사자·기업담당자 역할 및 부서 목록이 함께 바뀝니다. */
export function OfficerView() {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [officerId, setOfficerId] = useState("");
  const [status, setStatus] = useState<Console | null>(null);
  const [domainInfo, setDomainInfo] = useState<DomainProfile | null>(null);
  const [lang, setLang] = useState<LangCode>("ko");
  const [langs, setLangs] = useState(DEFAULT_LANGUAGES);
  const [opening, setOpening] = useState(false);
  const [basis, setBasis] = useState("");
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    invoke<Console>("console_status")
      .then(setStatus)
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    refresh();
    invoke<DomainProfile>("get_domain").then(setDomainInfo).catch(() => {});
    invoke<LanguageDto>("get_language")
      .then((dto) => {
        setLang(dto.code);
        setLangs(dto.languages);
      })
      .catch(() => {});
    const stop = listen("intake_changed", () => refresh());
    const stopDomain = listen<DomainProfile>("domain_changed", (e) => setDomainInfo(e.payload));
    const stopLang = listen<LanguageDto>("language_changed", (e) => setLang(e.payload.code));
    return () => {
      void stop.then((f) => f());
      void stopDomain.then((f) => f());
      void stopLang.then((f) => f());
    };
  }, [refresh]);

  async function switchLang(next: LangCode) {
    setError(null);
    try {
      const updated = await invoke<LanguageDto>("set_language", { lang: next });
      setLang(updated.code);
      setLangs(updated.languages);
    } catch (e) {
      setError(String(e));
    }
  }

  async function switchDomain(next: WorkspaceDomain) {
    setError(null);
    try {
      const updated = await invoke<DomainProfile>("set_domain", { domain: next });
      setDomainInfo(updated);
    } catch (e) {
      setError(String(e));
    }
  }

  async function toggle(on: boolean) {
    setError(null);
    try {
      await invoke("set_automation", { input: { on, approver_id: officerId, legal_basis: basis } });
      setOpening(false);
      setBasis("");
      refresh();
    } catch (e) {
      setError(String(e));
    }
  }

  const domains = domainInfo?.domains ?? DEFAULT_DOMAIN_CHOICES;
  const activeDomain = domainInfo?.domain ?? "civil";
  const ui = uiFor(lang);

  return (
    <main className="officer">
      <header className="officer-header">
        <strong>{domainInfo?.console_title ?? "zorogravity 심사 콘솔"}</strong>
        <nav className="domain-tabs" aria-label="도메인 모드">
          {domains.map((d) => (
            <button key={d.key} className={d.domain === activeDomain ? "teal" : "plain"} onClick={() => switchDomain(d.domain)}>
              {d.icon} {d.label}
            </button>
          ))}
        </nav>
        <label className="inline">
          {ui.langLabel}
          <select aria-label={ui.langLabel} value={lang} onChange={(e) => switchLang(e.target.value as LangCode)}>
            {langs.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
        </label>
        <span className="grow" />
        <label className="inline">
          {domainInfo?.reviewer_id_label ?? "담당자 사번"}
          <input id="officer-id" value={officerId} placeholder={domainInfo?.reviewer_id_placeholder ?? "예: A-1024"} onChange={(e) => setOfficerId(e.target.value)} />
        </label>
        {status?.automation ? (
          <button id="auto-off" className="danger" onClick={() => toggle(false)}>
            {ui.autoOff}
          </button>
        ) : (
          <button id="auto-open" className="plain" disabled={!officerId.trim()} onClick={() => setOpening((o) => !o)}>
            {ui.autoOn}
          </button>
        )}
        <em className={`tag ${status?.automation ? "auto" : ""}`}>{status?.automation ? ui.autoMode : ui.assistMode}</em>
        <button className="plain" onClick={() => setSettingsOpen((open) => !open)}>
          {settingsOpen ? ui.closeSettings : ui.settings}
        </button>
      </header>
      {opening && (
        <div className="auto-form">
          <label className="inline wide">
            {domainInfo?.basis_label ?? "법령 근거"}
            <input id="auto-basis" value={basis} placeholder="자동화 처리의 근거 조항·규정" onChange={(e) => setBasis(e.target.value)} />
          </label>
          <button id="auto-on" className="green" disabled={!basis.trim()} onClick={() => toggle(true)}>
            켜기
          </button>
        </div>
      )}
      {error && <p className="error bar-error">{error}</p>}
      <div className="officer-body">
        <IntakeView officerId={officerId} onCounts={refresh} />
        {/* 설정이 닫혀 있어도 다운로드 이벤트를 받도록 항상 둡니다. */}
        <ModelSettings open={settingsOpen} onOpen={() => setSettingsOpen(true)} />
      </div>
      <footer className="tables">
        <span>엔진 {status?.engine ?? "-"}</span>
        <span>확인 대기 {status?.active ?? 0}건</span>
        <span>보관 문서 {status?.archived ?? 0}건</span>
        <span>합성 관계망 {status?.graph_nodes ?? 0}노드</span>
        <span>감사 기록 {status?.audit_count ?? 0}건</span>
        {status?.audit_last[0] && <span className="audit-tail">{status.audit_last[0]}</span>}
      </footer>
    </main>
  );
}
