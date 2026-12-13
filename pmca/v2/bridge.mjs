import { spawn } from "node:child_process";
export const kinds = ["auto","calc","threads","workers","count","sha256","ask","code","text","validate"];
export const description = "PMCA v2. Use calc for exact arithmetic, count or sha256 for text, threads or workers for CPU capacity. Use validate with language and inline source to check existing code or data locally. Use dependencies as the language to check a JSON dependency graph. Use code with language to generate a standalone file. Supply tests for functions when sandbox execution is enabled. Use ask for design decisions and reviews. Model tasks send inline context to local Qwen4. Omit secrets.";
export function invoke(input,signal) {
  if (input.tasks !== undefined && (!Array.isArray(input.tasks) || Object.keys(input).length!==1))
    throw new Error("Pass tasks alone or a single request.");
  return new Promise((resolve,reject)=>{
    const child=spawn(process.env.PMCA_PYTHON,["-E","-P","-m","pmca.v2"],{stdio:["pipe","pipe","pipe"],detached:true,cwd:process.env.PMCA_ROOT});
    let data="";
    const stop=()=>{try{process.kill(-child.pid,"SIGTERM")}catch{}};
    const timer=setTimeout(stop,450000);
    signal?.addEventListener("abort",stop,{once:true});
    if(signal?.aborted)stop();
    child.stdin.on("error",()=>{});
    child.stderr.resume();
    child.stdout.setEncoding("utf8").on("data",chunk=>{data+=chunk;if(data.length>1048576)stop()});
    child.on("error",err=>{clearTimeout(timer);signal?.removeEventListener("abort",stop);reject(err)});
    child.on("close",code=>{
      clearTimeout(timer);
      signal?.removeEventListener("abort",stop);
      if(signal?.aborted)return reject(new Error("PMCA cancelled"));
      if(code!==0 && code!==3)return reject(new Error("PMCA failed. Check request fields and local service."));
      try{const response=JSON.parse(data);resolve(JSON.stringify(input.tasks ? response.records : response.records[0]))}catch(e){reject(e)}
    });
    child.stdin.end(JSON.stringify(input.tasks ?? input));
  });
}
