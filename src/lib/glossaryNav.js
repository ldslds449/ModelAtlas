/* glossarySections.js 加上全部術語和比較表當預設值 */
import { TERMS, CATEGORIES } from "./glossary.js";
import { COMPARISONS } from "./comparisons.js";
import * as nav from "./glossarySections.js";
export { SECTIONS, CAT_COLOR, sectionOf, shortName } from "./glossarySections.js";

for (const c of CATEGORIES) if (!nav.CAT_COLOR[c] || !nav.SECTIONS.some(s => s.cats.includes(c))) console.warn(`glossarySections：類別「${c}」沒有放進 SECTIONS / CAT_COLOR`);

export const groupsOf = (cat, list = TERMS) => nav.groupsOf(cat, list);
export const searchGlossary = (q, list = TERMS) => nav.searchGlossary(q, list, COMPARISONS);
