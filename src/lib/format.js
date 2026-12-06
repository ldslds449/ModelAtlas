export const prod = a => a.reduce((x,y)=>x*y,1);
export function fmtP(n){ if(n>=1e9) return (n/1e9).toFixed(2)+"B"; if(n>=1e6) return (n/1e6).toFixed(1)+"M"; if(n>=1e3) return (n/1e3).toFixed(1)+"K"; return String(n); }
export const fmtEps = e => (e>0 && e<1e-3) ? e.toExponential().replace("e-","e-") : String(e);
export const fmtShape = sh => "[" + sh.join(", ") + "]";
export const esc = s => String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
export function fmtBytes(b){ const u=["B","KB","MB","GB","TB"]; let i=0; while(b>=1024&&i<4){b/=1024;i++} return b.toFixed(i?1:0)+" "+u[i]; }
/** 比例顯示成百分比；有值但小於 0.1% 時寫「<0.1%」，不要顯示成 0.0% */
export const fmtPct = r => r > 0 && r < 0.001 ? "<0.1%" : (r * 100).toFixed(1) + "%";
