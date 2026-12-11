#version 460 core
in vec2 vUv;
layout(location=0) out vec4 outColor;
layout(location=1) out vec4 outAlphaMeta;
layout(binding=0) uniform sampler2D uOpaque;
layout(binding=1) uniform sampler2D uAccum;
layout(binding=2) uniform sampler2D uReveal;
layout(binding=3) uniform sampler2D uFront;
void main(){ vec3 bg=texture(uOpaque,vUv).rgb;vec4 tail=texture(uAccum,vUv);float T=clamp(texture(uReveal,vUv).r,0,1);vec4 f=texture(uFront,vUv);vec3 c=tail.a>1e-7?tail.rgb/tail.a:vec3(0);outColor=vec4(f.rgb+(1-f.a)*(c*(1-T)+bg*T),1);outAlphaMeta=vec4(1-(1-f.a)*T,1,0,1); }
