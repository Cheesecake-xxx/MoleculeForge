import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig({plugins:[react()],define:{global:'globalThis'},server:{proxy:{'/api':'http://127.0.0.1:8000'}},build:{commonjsOptions:{transformMixedEsModules:true},chunkSizeWarningLimit:6000}});
