import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "in.projectxhub.lumo",
  appName: "LUMO AI",
  webDir: "out",
  bundledWebRuntime: false,
  server: {
    url: "https://projectxhub.in",
    cleartext: false,
    androidScheme: "https",
  },
  plugins: {
    SplashScreen: {
      launchShowDuration: 1200,
      backgroundColor: "#09090b",
      showSpinner: false,
    },
    StatusBar: {
      style: "DARK",
      backgroundColor: "#09090b",
    },
    Keyboard: {
      resize: "body",
      style: "DARK",
    },
  },
};

export default config;
