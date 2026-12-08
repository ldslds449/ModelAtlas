import { mount } from "svelte";
import "katex/dist/katex.min.css";
import "./app.css";
import App from "./App.svelte";
import { installScrollChain } from "./lib/scrollChain.js";
import { installScrollMemory } from "./lib/scrollMemory.js";

installScrollChain();
installScrollMemory();

export default mount(App, { target: document.getElementById("app") });
