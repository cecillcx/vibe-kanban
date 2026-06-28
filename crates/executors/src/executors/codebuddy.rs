use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
use derivative::Derivative;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use ts_rs::TS;
use workspace_utils::msg_store::MsgStore;

use crate::{
    approvals::ExecutorApprovalService,
    command::{CmdOverrides, CommandBuildError, CommandBuilder, apply_overrides},
    env::ExecutionEnv,
    executor_discovery::ExecutorDiscoveredOptions,
    executors::{
        AppendPrompt, AvailabilityInfo, BaseCodingAgent, ExecutorError, SlashCommandDescription,
        SpawnedChild, StandardCodingAgentExecutor, gemini::AcpAgentHarness,
    },
    logs::utils::patch,
    model_selector::PermissionPolicy,
    profile::ExecutorConfig,
};

#[derive(Derivative, Clone, Serialize, Deserialize, TS, JsonSchema)]
#[derivative(Debug, PartialEq)]
pub struct CodeBuddy {
    #[serde(default)]
    pub append_prompt: AppendPrompt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yolo: Option<bool>,
    #[serde(flatten)]
    pub cmd: CmdOverrides,
    #[serde(skip)]
    #[ts(skip)]
    #[derivative(Debug = "ignore", PartialEq = "ignore")]
    pub approvals: Option<Arc<dyn ExecutorApprovalService>>,
}

impl CodeBuddy {
    fn build_command_builder(&self) -> Result<CommandBuilder, CommandBuildError> {
        // CodeBuddy is invoked via its globally installed `codebuddy` CLI.
        // (The `@tencent-ai/codebuddy-code` package exposes its binary as `codebuddy`,
        // not a same-named bin, so `npx <package>` cannot resolve an executable.)
        let mut builder = CommandBuilder::new("codebuddy");

        if self.yolo.unwrap_or(false) {
            builder = builder.extend_params(["-y"]);
        }
        builder = builder.extend_params(["--acp"]);
        apply_overrides(builder, &self.cmd)
    }

    /// Extract the `description:` field from a markdown frontmatter block.
    fn extract_description(content: &str) -> Option<String> {
        if !content.starts_with("---") {
            return None;
        }
        let end = content[3..].find("---")?;
        let frontmatter = &content[3..3 + end];
        for line in frontmatter.lines() {
            if let Some(rest) = line.trim().strip_prefix("description:") {
                let desc = rest.trim();
                if !desc.is_empty() {
                    return Some(desc.to_string());
                }
            }
        }
        None
    }

    /// Scan a `<base>/commands` directory for `*.md` slash command definitions.
    /// Returns a map of command name -> optional description.
    fn scan_commands_dir(base: &Path, out: &mut BTreeMap<String, Option<String>>) {
        let dir = base.join("commands");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "md")
                && let Some(name) = path.file_stem().and_then(|s| s.to_str())
            {
                let desc = std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|c| Self::extract_description(&c));
                out.entry(name.to_string()).or_insert(desc);
            }
        }
    }

    /// Discover CodeBuddy slash commands from the project-level `.codebuddy/commands`
    /// directory (takes precedence) and the global `~/.codebuddy/commands` directory.
    fn discover_slash_commands(
        workdir: Option<&Path>,
        repo_path: Option<&Path>,
    ) -> Vec<SlashCommandDescription> {
        let mut commands: BTreeMap<String, Option<String>> = BTreeMap::new();

        // Global commands (~/.codebuddy/commands)
        if let Some(home) = dirs::home_dir() {
            Self::scan_commands_dir(&home.join(".codebuddy"), &mut commands);
        }

        // Project-level commands (<repo|workdir>/.codebuddy/commands) override globals
        let project_roots: Vec<PathBuf> = [repo_path, workdir]
            .into_iter()
            .flatten()
            .map(|p| p.to_path_buf())
            .collect();
        for root in project_roots {
            let mut project: BTreeMap<String, Option<String>> = BTreeMap::new();
            Self::scan_commands_dir(&root.join(".codebuddy"), &mut project);
            for (name, desc) in project {
                commands.insert(name, desc);
            }
        }

        commands
            .into_iter()
            .map(|(name, description)| SlashCommandDescription { name, description })
            .collect()
    }
}

#[async_trait]
impl StandardCodingAgentExecutor for CodeBuddy {
    fn apply_overrides(&mut self, executor_config: &ExecutorConfig) {
        if let Some(permission_policy) = executor_config.permission_policy.clone() {
            self.yolo = Some(matches!(permission_policy, PermissionPolicy::Auto));
        }
    }

    fn use_approvals(&mut self, approvals: Arc<dyn ExecutorApprovalService>) {
        self.approvals = Some(approvals);
    }

    async fn spawn(
        &self,
        current_dir: &Path,
        prompt: &str,
        env: &ExecutionEnv,
    ) -> Result<SpawnedChild, ExecutorError> {
        let codebuddy_command = self.build_command_builder()?.build_initial()?;
        let combined_prompt = self.append_prompt.combine_prompt(prompt);
        let harness = AcpAgentHarness::with_session_namespace("codebuddy_sessions");
        let approvals = if self.yolo.unwrap_or(false) {
            None
        } else {
            self.approvals.clone()
        };
        harness
            .spawn_with_command(
                current_dir,
                combined_prompt,
                codebuddy_command,
                env,
                &self.cmd,
                approvals,
            )
            .await
    }

    async fn spawn_follow_up(
        &self,
        current_dir: &Path,
        prompt: &str,
        session_id: &str,
        _reset_to_message_id: Option<&str>,
        env: &ExecutionEnv,
    ) -> Result<SpawnedChild, ExecutorError> {
        let codebuddy_command = self.build_command_builder()?.build_follow_up(&[])?;
        let combined_prompt = self.append_prompt.combine_prompt(prompt);
        let harness = AcpAgentHarness::with_session_namespace("codebuddy_sessions");
        let approvals = if self.yolo.unwrap_or(false) {
            None
        } else {
            self.approvals.clone()
        };
        harness
            .spawn_follow_up_with_command(
                current_dir,
                combined_prompt,
                session_id,
                codebuddy_command,
                env,
                &self.cmd,
                approvals,
            )
            .await
    }

    fn normalize_logs(
        &self,
        msg_store: Arc<MsgStore>,
        worktree_path: &Path,
    ) -> Vec<tokio::task::JoinHandle<()>> {
        crate::executors::acp::normalize_logs(msg_store, worktree_path)
    }

    // MCP configuration methods
    fn default_mcp_config_path(&self) -> Option<std::path::PathBuf> {
        dirs::home_dir().map(|home| home.join(".codebuddy").join("settings.json"))
    }

    fn get_availability_info(&self) -> AvailabilityInfo {
        let mcp_config_found = self
            .default_mcp_config_path()
            .map(|p| p.exists())
            .unwrap_or(false);

        let installation_indicator_found = dirs::home_dir()
            .map(|home| home.join(".codebuddy").join("installation_id").exists())
            .unwrap_or(false);

        if mcp_config_found || installation_indicator_found {
            AvailabilityInfo::InstallationFound
        } else {
            AvailabilityInfo::NotFound
        }
    }

    fn get_preset_options(&self) -> ExecutorConfig {
        ExecutorConfig {
            executor: BaseCodingAgent::CodeBuddy,
            variant: None,
            model_id: None,
            agent_id: None,
            reasoning_id: None,
            permission_policy: Some(if self.yolo.unwrap_or(false) {
                PermissionPolicy::Auto
            } else {
                PermissionPolicy::Supervised
            }),
        }
    }

    async fn discover_options(
        &self,
        workdir: Option<&std::path::Path>,
        repo_path: Option<&std::path::Path>,
    ) -> Result<futures::stream::BoxStream<'static, json_patch::Patch>, ExecutorError> {
        let slash_commands = Self::discover_slash_commands(workdir, repo_path);
        let options = ExecutorDiscoveredOptions {
            slash_commands,
            loading_models: false,
            loading_agents: false,
            loading_slash_commands: false,
            ..Default::default()
        };
        Ok(Box::pin(futures::stream::once(async move {
            patch::executor_discovered_options(options)
        })))
    }
}
