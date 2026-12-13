import {pathToFileURL} from "node:url";
import {homedir} from "node:os";
import {join} from "node:path";
const config=process.env.OPENCODE_CONFIG_DIR || join(process.env.XDG_CONFIG_HOME || join(homedir(),".config"),"opencode");
const {tool}=await import(pathToFileURL(join(config,"node_modules","@opencode-ai","plugin","dist","index.js")).href);
import { description, invoke, kinds } from "./bridge.mjs";
const z=tool.schema;
const literal=z.union([z.number().int(),z.boolean(),z.string()]);
const fields={kind:z.enum(kinds).optional(),q:z.string().describe("Inline task, text or arithmetic expression").optional(),
    language:z.string().min(1).max(128).optional(),
    check:z.enum(["syntax","compile","test"]).optional(),
    tests:z.object({function:z.string(),cases:z.array(z.object({
        args:z.array(literal).max(12),expected:literal
    }).strict()).min(1).max(32)}).strict().optional(),
    jobs:z.number().int().positive().optional(),slots:z.number().int().positive().optional(),
    pid:z.number().int().positive().optional(),division:z.enum(["floor","trunc"]).optional()};
const pmca=tool({
  description,
  args:{...fields,tasks:z.array(z.object(fields).strict()).min(1).max(32).optional()},
  async execute(args,ctx){return invoke(args,ctx.abort)}
});
export default async () => ({tool:{pmca}});
