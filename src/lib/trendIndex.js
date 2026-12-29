/* 論文庫的「相關趨勢」只需要這些欄位。用 `?computed` 引用（說明見 homeData.js） */
import { TRENDS } from "./trends.js";
export default TRENDS.map(({ id, title, terms, papers }) => ({ id, title, terms, papers }));
