export type LangCode = "ko" | "en" | "zh" | "ja" | "fr" | "es" | "de" | "ru";

export interface LangChoice {
  code: LangCode;
  label: string;
}

export interface LanguageDto {
  lang: LangCode;
  code: LangCode;
  label: string;
  languages: LangChoice[];
}

export const DEFAULT_LANGUAGES: LangChoice[] = [
  { code: "ko", label: "한국어" },
  { code: "en", label: "English" },
  { code: "zh", label: "中文" },
  { code: "ja", label: "日本語" },
  { code: "fr", label: "Français" },
  { code: "es", label: "Español" },
  { code: "de", label: "Deutsch" },
  { code: "ru", label: "Русский" },
];

export interface UiStrings {
  autoOff: string;
  autoOn: string;
  autoMode: string;
  assistMode: string;
  settings: string;
  closeSettings: string;
  scanStart: string;
  noDocs: string;
  backHome: string;
  langLabel: string;
  enginePrefix: string;
}

const STRINGS: Record<LangCode, UiStrings> = {
  ko: {
    autoOff: "자동화 끄기",
    autoOn: "자동화 켜기",
    autoMode: "자동화 모드",
    assistMode: "보조 모드",
    settings: "설정",
    closeSettings: "설정 닫기",
    scanStart: "스캔 시작",
    noDocs: "서류 없이 신청",
    backHome: "처음으로",
    langLabel: "언어",
    enginePrefix: "엔진",
  },
  en: {
    autoOff: "Disable Auto",
    autoOn: "Enable Auto",
    autoMode: "Auto Mode",
    assistMode: "Assist Mode",
    settings: "Settings",
    closeSettings: "Close Settings",
    scanStart: "Start Scan",
    noDocs: "Apply Without Docs",
    backHome: "Start Over",
    langLabel: "Language",
    enginePrefix: "Engine",
  },
  zh: {
    autoOff: "关闭自动审批",
    autoOn: "开启自动审批",
    autoMode: "自动模式",
    assistMode: "辅助模式",
    settings: "设置",
    closeSettings: "关闭设置",
    scanStart: "开始扫描",
    noDocs: "无文件申请",
    backHome: "返回首页",
    langLabel: "语言",
    enginePrefix: "引擎",
  },
  ja: {
    autoOff: "自動化オフ",
    autoOn: "自動化オン",
    autoMode: "自動モード",
    assistMode: "補助モード",
    settings: "設定",
    closeSettings: "設定を閉じる",
    scanStart: "スキャン開始",
    noDocs: "書類なしで申請",
    backHome: "最初へ",
    langLabel: "言語",
    enginePrefix: "エンジン",
  },
  fr: {
    autoOff: "Désactiver auto",
    autoOn: "Activer auto",
    autoMode: "Mode auto",
    assistMode: "Mode assisté",
    settings: "Paramètres",
    closeSettings: "Fermer",
    scanStart: "Lancer le scan",
    noDocs: "Sans document",
    backHome: "Accueil",
    langLabel: "Langue",
    enginePrefix: "Moteur",
  },
  es: {
    autoOff: "Desactivar auto",
    autoOn: "Activar auto",
    autoMode: "Modo auto",
    assistMode: "Modo asistido",
    settings: "Ajustes",
    closeSettings: "Cerrar",
    scanStart: "Iniciar escaneo",
    noDocs: "Sin documentos",
    backHome: "Inicio",
    langLabel: "Idioma",
    enginePrefix: "Motor",
  },
  de: {
    autoOff: "Auto aus",
    autoOn: "Auto ein",
    autoMode: "Automatik",
    assistMode: "Assistenzmodus",
    settings: "Einstellungen",
    closeSettings: "Schließen",
    scanStart: "Scan starten",
    noDocs: "Ohne Belege",
    backHome: "Zurück",
    langLabel: "Sprache",
    enginePrefix: "Engine",
  },
  ru: {
    autoOff: "Выкл. авто",
    autoOn: "Вкл. авто",
    autoMode: "Авторежим",
    assistMode: "Ассистент",
    settings: "Настройки",
    closeSettings: "Закрыть",
    scanStart: "Начать скан",
    noDocs: "Без документов",
    backHome: "В начало",
    langLabel: "Язык",
    enginePrefix: "Движок",
  },
};

export function uiFor(code: LangCode | string): UiStrings {
  return STRINGS[(code in STRINGS ? code : "ko") as LangCode];
}
