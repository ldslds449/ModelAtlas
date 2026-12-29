/* 論文庫裡「研究中的方法」要用的東西：術語資料、卡片（圖解）和數學式。打開時才下載 */
import TermCard from "./TermCard.svelte";
import MathText from "./MathText.svelte";
import { METHODS, TERM_BY_ID } from "../lib/glossary.js";
import { SECTIONS, groupsOf, shortName, searchGlossary } from "../lib/glossaryNav.js";
export default { TermCard, MathText, METHODS, TERM_BY_ID, SECTIONS, groupsOf, shortName, searchGlossary };
