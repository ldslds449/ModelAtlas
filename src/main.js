import { mount } from "svelte";
import "katex/dist/katex.min.css";
import "./app.css";
import App from "./App.svelte";
import { installScrollChain } from "./lib/scrollChain.js";
import { installScrollMemory } from "./lib/scrollMemory.js";

installScrollChain();
installScrollMemory();

const target = document.getElementById("app");
target.replaceChildren();   // 清掉 index.html 裡「載入中」的畫面
export default mount(App, { target });
