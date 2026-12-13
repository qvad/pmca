import { description, invoke, kinds } from "./bridge.mjs";
export default function(pi) {
  const model=process.env.PMCA_MODEL;
  if (model) {
    pi.registerProvider("pmca-local", {
      baseUrl:process.env.PMCA_URL, apiKey:"local", api:"openai-completions",
      models:[{id:model,name:"Qwen4",reasoning:true,input:["text"],contextWindow:65536,maxTokens:8192,
        cost:{input:0,output:0,cacheRead:0,cacheWrite:0},compat:{supportsDeveloperRole:false,supportsReasoningEffort:true}}]
    });
    pi.on("before_provider_request", (event,ctx)=>{
      if(ctx.model?.provider==="pmca-local") return {...event.payload,temperature:0,reasoning_effort:event.payload.reasoning_effort??"high"};
    });
  }
  const literal={anyOf:[{type:"integer"},{type:"boolean"},{type:"string"}]};
  const fields={
      kind:{type:"string",enum:kinds},q:{type:"string",description:"Inline task, text or arithmetic expression"},
      language:{type:"string",minLength:1,maxLength:128},
      check:{type:"string",enum:["syntax","compile","test"]},
      tests:{type:"object",additionalProperties:false,required:["function","cases"],properties:{
        function:{type:"string"},cases:{type:"array",minItems:1,maxItems:32,items:{
          type:"object",additionalProperties:false,required:["args","expected"],properties:{
            args:{type:"array",maxItems:12,items:literal},expected:literal
          }
        }}
      }},
      jobs:{type:"integer",minimum:1},slots:{type:"integer",minimum:1},pid:{type:"integer",minimum:1},
      division:{type:"string",enum:["floor","trunc"]}
  };
  pi.registerTool({
    name:"pmca",label:"PMCA v2",description,
    parameters:{type:"object",additionalProperties:false,properties:{
      ...fields, tasks:{type:"array",minItems:1,maxItems:32,items:{type:"object",additionalProperties:false,properties:fields}}
    }},
    async execute(id,args,signal) {
      const text=await invoke(args,signal);
      return {content:[{type:"text",text}],details:{version:2}};
    }
  });
}
